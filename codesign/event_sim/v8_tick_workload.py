"""Adapt ordinary serial V8 staged gate/up work to the common Tick workload."""
from ..tick_e2e.event_ir import Event, Graph, Lease
from ..tick_e2e.inventory import Quantity
from ..tick_e2e.workload import run


def simulate(plan, price, *, identity):
    """Use the live gate order, fanout and padded wire bytes from the plan.

    The price callback supplies cp0_tick quantities per paid event. The input
    plan ends at native down boundaries, whose service must also be supplied.
    """
    graph, bindings = build_graph(plan, identity=identity)
    prices = {event.id: price(event.operation, bindings.get(event.id))
              for event in graph.events if event.service_ref is not None}
    return run(graph, prices, identity=identity, bindings=bindings)


def build_graph(plan, *, identity):
    """Return the dependency graph and its source bindings without pricing."""
    if plan["schema"] != "tick-packed-reader-plan-v1":
        raise ValueError("expected the linked V8 reader plan")
    events = []
    leases = []
    bindings = {}

    def add(key, operation, predecessors, resources=(), binding=None, size=None, *,
            reads=(), writes=()):
        if binding is not None:
            bindings[key] = binding
        events.append(Event(key, operation, tuple(predecessors), resources, identity,
                            operation if resources else None,
                            Quantity(size, "byte", "bound_manifest", identity) if size else None,
                            reads, writes))

    add("route_and_prepare", "route_prepare", (), ("cpu",))
    generation = 0
    for expert in plan["experts"]:
        for request in expert["requests"]:
            key = request["op_id"]
            sd, pi, release = (f"{key}.{suffix}" for suffix in ("sd", "pi", "release"))
            bytes_on_wire = request["backing_bytes"]
            cart = f"cart@{generation}"
            ram = f"landing@{generation}"
            add(sd, "sd_stage", (request["synchronous_predecessor"],), ("sd", "cart"),
                request, bytes_on_wire, writes=(cart,))
            add(pi, "pi_transfer", (sd,), ("pi", "cart"),
                request, bytes_on_wire, reads=(cart,), writes=(ram,))
            previous = pi
            for consumer in request["consumers"]:
                use = f"{key}.p{consumer['position_id']}.project"
                add(use, "projection", (previous,), ("rsp",),
                    {"packet_id": request["packet_id"], **consumer}, reads=(ram,))
                previous = use
            add(release, "release", (previous,))
            leases.extend((Lease("cart", generation, sd, pi),
                           Lease("landing", generation, pi, release)))
            generation += 1
        for drain in expert["gate_drains"]:
            add(drain["op_id"], "gate_drain", (drain["predecessor"],), ("rsp",), drain)
        add(expert["completion"], "native_down", (expert["down_predecessor"],), ("cpu",),
            {"expert": expert["expert"], "consumers": expert["consumers"]})
    add("combine", "combine", (plan["combine_predecessor"],), ("cpu",))
    return Graph(tuple(events), tuple(leases), complete=True), bindings


# Author · tensor64-sim · Codex GPT-6 · 01a2b8a5-5b30-79f3-b083-9d908115000d
