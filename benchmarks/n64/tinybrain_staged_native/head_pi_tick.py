"""Schedule ordered consumers of an immutable resident stream on two landings."""
from codesign.tick_e2e.cpsat import compute_critical_path
from codesign.tick_e2e.event_ir import Event, Graph, Lease
from codesign.tick_e2e.inventory import Quantity
from codesign.tick_e2e.replay import replay
from codesign.tick_e2e.verify_schedule import Interval, verify_schedule
from codesign.tick_e2e.workload import run


def validate_ranges(landings, exclusions, capacity):
    if len(landings) != 2 or capacity <= 0:
        raise ValueError("two landing grants required")
    for i, (start,end) in enumerate(landings):
        if start < 0 or start % 64 or end-start < capacity:
            raise ValueError("insufficient aligned landing")
        for lo,hi in (*exclusions, *landings[:i]):
            if start < hi and lo < end:
                raise ValueError("landing alias")


def schedule(packets, costs, *, landings, capacity, exclusions, active, identity):
    validate_ranges(landings, exclusions, capacity)
    if not packets or len(packets) != len(costs):
        raise ValueError("missing packet or prices")
    events = [Event("resident", "resident.ready", (), (), identity)]
    leases = [Lease("resident", 0, "resident", "done")]
    prices, bindings = {}, {}
    for i, (packet, cost) in enumerate(zip(packets, costs)):
        slot = packet["slot"]
        if slot != i % 2 or not 0 < packet["valid"] <= packet["padded"] <= capacity:
            raise ValueError("invalid landing or packet size")
        dst = f"landing{slot}"
        generation = i//2
        lease = f"{dst}@{generation}"

        def add(op, deps, resources=(), reads=(), writes=(), size=None):
            name = f"{i}.{op}"
            service = None
            if resources:
                service = name
                prices[name] = cost[op]
            events.append(Event(name, op, tuple(dict.fromkeys(deps)), resources, identity,
                                service, size, reads, writes))
            return name

        deps = ["resident"]
        if i:
            deps.append(f"{i-1}.publish")
            if not active or packet.get("fence"):
                deps.append(f"{i-1}.release")
        if i >= 2:
            deps.append(f"{i-2}.release")
        acquire = add("acquire", deps)
        cpu = ("cpu",)
        cache = add("cache", [acquire], cpu, writes=(lease,))
        arm = add("arm", [cache], cpu)
        issued = add("issue", [arm], cpu)
        ticket = f"ticket@{i}"
        dma = add("transfer", [issued], ("transfer_engine",), reads=("resident@0",),
                  writes=(lease,ticket), size=Quantity(packet["padded"], "byte", "descriptor", identity))
        bindings[dma] = {**packet, "destination": landings[slot][0]}
        join = add("join", [dma]+([f"{i-1}.release"] if i else []), cpu, reads=(ticket,))
        restore = add("restore", [join], cpu)
        leases.append(Lease("ticket", i, issued, restore))
        publish = add("publish", [restore], cpu)
        use_deps = [publish]
        if i:
            use_deps.append(f"{i-1}.release")
        if active and i+1 < len(packets) and not packets[i+1].get("fence"):
            use_deps.append(f"{i+1}.issue")
        project = add("consume", use_deps, ("consumer",), reads=(lease,))
        final = add("final_use", [project], reads=(lease,))
        if packet.get("reduce") and i+1 < len(packets):
            final = add("ordered_reduce", [final])
        released = add("release", [final])
        leases.append(Lease(dst, generation, acquire, released))
    last = add("ordered_reduce", [released]) if packets[-1].get("reduce") else released
    events.append(Event("done", "done", (last,), (), identity))
    graph = Graph(tuple(events), tuple(leases), complete=True)
    witness = {s.event_id: Interval(s.start,s.end) for s in replay(graph, prices)}
    end = verify_schedule(graph, prices, witness)
    critical = compute_critical_path(graph, prices)
    if end != critical:
        raise ValueError("resource conflict above dependency lower bound")
    result = run(graph, prices, identity=identity, witness=witness, bindings=bindings)
    result["critical"] = critical
    return result


# Author · packed-executor · Codex GPT-6.3 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
