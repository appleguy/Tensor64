"""One-transfer lookahead refinement of an ordered Tick consumer graph."""
from dataclasses import replace

from codesign.tick_e2e.cpsat import compute_critical_path, solve
from codesign.tick_e2e.event_ir import Event, Graph, Lease
from codesign.tick_e2e.inventory import Quantity
from codesign.tick_e2e.replay import replay
from codesign.tick_e2e.verify_schedule import Interval, verify_schedule
from codesign.tick_e2e.workload import run


def schedule(base, prices, requests, bindings, *, hits, early, costs, identity):
    """early contains successor request IDs. All requests share one landing.

    The staging area can be recycled once its transfer has joined and the
    controller has been restored. Incoming retained sources survive the wave.
    """
    events = {e.id: e for e in base.events}
    leases = list(base.leases)
    prices, bindings = dict(prices), dict(bindings)
    previous = None
    last_release = last_source = None
    if not early <= {r.id for r in requests[1:]} - hits:
        raise ValueError("invalid early transfer")
    for i, request in enumerate(requests):
        key = request.id
        use, = request.consumers
        original = events[use]
        incoming = key in hits
        source = "resident." + key if incoming else "staging"
        src, dst = f"{source}@{i}", f"landing@{i}"
        control = costs[key]

        def add(op, deps, resources=(), price=None, reads=(), writes=(), size=None):
            name = key + "." + op
            if name in events:
                raise ValueError(name)
            events[name] = Event(name, op, tuple(dict.fromkeys(deps)), resources,
                                 identity, name if price else None, size, reads, writes)
            if price:
                prices[name] = price
            return name

        deps = [request.known_after]
        if last_source:
            deps.append(last_source)
        if key not in early:
            deps.extend(original.prerequisites)
            if last_release:
                deps.append(last_release)
        else:
            if previous.id in hits or previous.consumers[-1] not in original.prerequisites:
                raise ValueError("early transfer outside adjacent miss pair")
            deps.append(previous.id + ".reader_tail")
        cpu = ("cpu",)
        if incoming:
            acquire = add("carry_ack", deps)
            ready = acquire
        else:
            acquire = add("select", deps, cpu, control["select"])
            issue = add("issue", [acquire], cpu, control["submit"])
            service = add("service", [issue], ("source_engine", "bus"), request.sd,
                          writes=(src,), size=Quantity(request.band.sd_bytes, "byte", "manifest", identity))
            if key in early:
                prior = events[previous.consumers[-1]]
                events[prior.id] = replace(prior, prerequisites=prior.prerequisites + (issue,))
            # Completion observed only after returning from the current consumer.
            ready = add("ready", [service] + ([last_release] if last_release else []),
                        cpu, control["poll"])
        hold = add("landing_acquire", [ready, *original.prerequisites] +
                   ([last_release] if last_release else []))
        clean = add("cache", [hold], cpu, control["cache"])
        arm = add("arm", [clean], cpu, control["arm"])
        move = add("transfer", [arm], ("destination_engine", "bus"), request.pi,
                   reads=(src,), writes=(dst,),
                   size=Quantity(request.band.pi_bytes, "byte", "manifest", identity))
        join = add("join", [move], cpu, request.join)
        restore = add("restore", [join], cpu, control["restore"])
        last_source = add("source_done", [restore])
        overhead = add("reader_tail", [last_source], cpu, control["tail"])
        events[use] = replace(original, prerequisites=(*original.prerequisites, overhead),
                              reads=(*original.reads, dst))
        last_release = add("release", [use])
        leases.extend((Lease(source, i, acquire, "done" if incoming else last_source),
                       Lease("landing", i, hold, last_release)))
        bindings[move] = bindings[key] if key in bindings else {"request": key}
        bindings.pop(key, None)
        previous = request
    events["done"] = replace(events["done"], prerequisites=events["done"].prerequisites +
                             (last_release,))
    graph = Graph(tuple(events.values()), tuple(leases), complete=base.complete)
    seed = {r.event_id: Interval(r.start, r.end) for r in replay(graph, prices)}
    seed_end = verify_schedule(graph, prices, seed)
    solution = solve(graph, prices, time_limit_seconds=0.6, warm_start_witness=seed)
    if not solution.witness and solution.status != "UNKNOWN":
        raise RuntimeError(solution.status)
    # Break makespan ties by dispatching fences immediately at last use.
    use_seed = solution.witness is None or seed_end <= solution.makespan
    result = run(graph, prices, identity=identity, bindings=bindings,
                 witness=seed if use_seed else solution.witness)
    result["witness_source"] = "verified_replay" if use_seed else "cp_sat"
    result.update(status=solution.status, bound=solution.objective_bound,
                  critical=compute_critical_path(graph, prices))
    return result


# Author · packed-executor · Codex GPT-6.3 · 01a2c000-8540-7c13-9b39-e5466f817b34 · trial-r79
