"""Half-open interval accounting for Tick Graph. Never mix witness and capture clocks."""
from collections import defaultdict
import json
from codesign.tick_e2e.codec import loads
from codesign.tick_e2e.replay import Span

STATES = ("work", "blocked", "eligible_idle", "unknown")
KINDS = {"work", "wait", "blocked", "idle", "eligible", "pending", "owned", "visible", "unknown"}


def attribute_workload(result, **kwargs):
    """Consume the public workload.run dictionary, including JSON round trips."""
    if result["schema"] != "t64.tick.workload-result.v1":
        raise ValueError("expected Tick workload")
    graph = loads(json.dumps(result["graph"]))
    out = attribute(graph, result["timeline"], **kwargs)
    return dict(out, identity=result["identity"])


def service_boundary(result, service_event, owner_events):
    """Split a modeled completion wait at an independently supplied owner frontier.

    The adapter identifies the service and the owner events that precede its
    join independently of that service. The wait ends at modeled completion.
    Join, observation and restore work have their own events and clocks.
    """
    if result["schema"] != "t64.tick.workload-result.v1":
        raise ValueError("expected Tick workload")
    owner_events = frozenset(owner_events)
    if not owner_events or service_event in owner_events:
        raise ValueError("expected independent owner events")
    graph = loads(json.dumps(result["graph"]))
    ancestry = {event.id: event.prerequisites for event in graph.events}
    if service_event not in ancestry or not owner_events <= ancestry.keys():
        raise ValueError("unknown service boundary event")
    pending = set(owner_events)
    visited = set()
    while pending:
        event_id = pending.pop()
        if event_id == service_event:
            raise ValueError("owner frontier depends on service completion")
        if event_id not in visited:
            visited.add(event_id)
            pending.update(ancestry[event_id])
    fragments = []
    owner_ends = {}
    for row in result["timeline"]:
        if row["event_id"] == service_event:
            fragments.append((row["start"], row["end"]))
        if row["event_id"] in owner_events:
            owner_ends[row["event_id"]] = max(row["end"], owner_ends.get(row["event_id"], 0))
    if not fragments or owner_events != owner_ends.keys():
        raise ValueError("missing service boundary events in replay")
    ready = max(owner_ends.values())
    launch = min(start for start, _ in fragments)
    completion = max(end for _, end in fragments)
    service = sum(end - start for start, end in fragments)
    exposed = sum(max(0, end - max(start, ready)) for start, end in fragments)
    wait = max(0, completion - ready)
    launch_wait = max(0, launch - ready)
    return {
        "owner_ready": ready,
        "launch": launch,
        "completion": completion,
        "hidden_service": service - exposed,
        "exposed_service": exposed,
        "launch_wait": launch_wait,
        "interruption_wait": wait - exposed - launch_wait,
        "completion_wait": wait,
    }


def attribute(graph, spans=(), *, observations=None, window=None, clock=None):
    """One report per call. Observations replace replay evidence, never fill from it.

    Observed input is an iterable of dicts (event_id, resource, start, end, kind,
    optional clock, predecessor, lease_id, cause). A common clock and explicit
    window are required for observed data. All endpoints are integer ticks.
    """
    events = {e.id: e for e in graph.events}
    rails = {r for e in events.values() for r in e.resources}
    modeled = observations is None
    rows, unresolved, timing, leases = [], [], {}, []
    if modeled:
        clock = "cp0_tick"
        spans = [s if isinstance(s, Span) else Span(**{k: s[k] for k in Span.__annotations__})
                 for s in spans]
        horizon = max((s.end for s in spans), default=0)
        window = (0, horizon) if window is None else window
        by_id = defaultdict(list)
        for s in spans:
            if (s.event_id not in events or tuple(s.resources) != events[s.event_id].resources
                    or not 0 <= s.dependency_ready <= s.start <= s.end):
                raise ValueError(f"invalid replay span {s.event_id}")
            by_id[s.event_id].append(s)
        released = defaultdict(set)
        for span in spans:
            if span.start < span.end:
                for rail in span.resources:
                    released[rail,span.end].add(span.event_id)
        for group in by_id.values():
            group.sort(key=lambda s: s.start)
        finish = {key: group[-1].end for key, group in by_id.items()}
        triggers = defaultdict(set)
        for key in by_id:
            e = events[key]
            if e.kind == "isr":
                triggers[e.triggered_by].add(key)
        for key, group in by_id.items():
            e = events[key]
            deps = set(e.prerequisites)
            if e.kind != "isr":
                for d in e.prerequisites:
                    deps.update(triggers[d])
            ready = group[0].dependency_ready
            latest = sorted(d for d in deps if finish.get(d) == ready)
            pred = latest[0] if ready and len(latest) == 1 and deps <= finish.keys() else None
            sole_from = max((finish[d] for d in deps if d != pred), default=0) if pred else ready
            timing[key] = dict(ready=ready, first_start=group[0].start, end=finish[key],
                               predecessor=pred, sole_from=sole_from, service=0, ready_wait=0,
                               waits=[])
            prior = ready
            for s in group:
                if s.start < prior:
                    raise ValueError("overlapping execution fragments")
                timing[key]["service"] += s.end - s.start
                timing[key]["ready_wait"] += s.start - prior
                if prior < s.start:
                    # This task waited even if the rail was occupied doing
                    # useful work. Identify only the holder at the final tick.
                    holders = set().union(*(released.get((r,s.start), ()) for r in s.resources))
                    timing[key]["waits"].append(dict(
                        start=prior, end=s.start, reason=s.wait_reason,
                        final_holder=next(iter(holders)) if len(holders) == 1 else None))
                for r in s.resources:
                    rows.append((s.start, s.end, r, "work", key, None, None))
                    if prior < s.start:
                        rows.append((prior, s.start, r, "ready", key, None, None))
                prior = s.end
        # Dependency gaps describe the next scheduled service on a rail.
        # Another ready task takes precedence over this candidate.
        for r in rails:
            cursor = 0
            for s in sorted((s for s in spans if r in s.resources and s.end > s.start),
                            key=lambda x: x.start):
                if cursor < s.dependency_ready:
                    t = timing[s.event_id]
                    rows.append((cursor, t["sole_from"], r, "dependency", s.event_id, None, None))
                    rows.append((max(cursor, t["sole_from"]), s.dependency_ready, r, "dependency",
                                 s.event_id, t["predecessor"], None))
                cursor = s.end
        for lease in graph.leases:
            a, b = lease.acquire, lease.release
            if a in by_id and b in finish:
                leases.append(dict(lease_id=f"{lease.region}@{lease.generation}",
                                   start=by_id[a][0].start, end=finish[b], acquire=a, release=b))
    else:
        if window is None:
            raise ValueError("observed window required")
        known = {f"{v.region}@{v.generation}" for v in graph.leases}
        for row in observations:
            r, key, kind = row["resource"], row["event_id"], row["kind"]
            rails.add(r)
            if kind not in KINDS:
                raise ValueError(f"unknown signal {kind}")
            a, b = row.get("start"), row.get("end")
            if not clock or row.get("clock", clock) != clock:
                reason = "unmatched_clock"
            elif key not in events:
                reason = "unmatched_event"
            elif type(a) is not int or type(b) is not int or b < a:
                reason = "unresolved_interval"
            elif kind == "eligible" and r not in events[key].resources:
                reason = "unmatched_resource"
            elif kind in ("owned", "visible") and not row.get("lease_id"):
                reason = "missing_lease"
            elif kind in ("owned", "visible") and row["lease_id"] not in known:
                reason = "unmatched_lease"
            else:
                pred = row.get("predecessor")
                if pred is not None and (kind not in ("blocked", "wait")
                                         or pred not in events[key].prerequisites):
                    unresolved.append(dict(row, reason="unsupported_predecessor"))
                    pred = None
                rows.append((a, b, r, kind, key, pred, row.get("cause")))
                if kind in ("owned", "visible"):
                    leases.append(dict(row))
                continue
            unresolved.append(dict(row, reason=reason))
    lo, hi = window
    if type(lo) is not int or type(hi) is not int or hi < lo:
        raise ValueError("invalid attribution window")
    # An idle sample alone never proves readiness. An adapter's eligibility
    # assertion must include permissions, any external grants and co-resources.
    # Require positive custody and visibility over every referenced input.
    access = defaultdict(list)
    for lease in leases:
        if "kind" in lease:
            access[lease["kind"], lease["lease_id"]].append(lease)
    changes = defaultdict(list, {lo: [], hi: []})
    for i, (a, b, r, kind, key, pred, cause) in enumerate(rows):
        a, b = max(lo, a), min(hi, b)
        if a < b:
            changes[a].append((r, kind, i, True))
            changes[b].append((r, kind, i, False))
    active = {r: defaultdict(set) for r in sorted(rails)}
    out = {r: dict(ticks=dict.fromkeys(STATES, 0), intervals=[], overlap=0, multi_rail=0,
                   explicit_wait=0, dependency_blocked=0, resource_blocked=0,
                   owned=0, visible=0, pending=0) for r in active}
    parallel, any_work, multi_rail = 0, 0, 0
    endpoints = sorted(changes)
    for a, b in zip(endpoints, endpoints[1:]):
        for r, kind, i, entering in changes[a]:
            (active[r][kind].add if entering else active[r][kind].remove)(i)
        dt = b-a
        busy = {r for r, x in active.items() if x["work"]}
        accepted = {}
        def usable(i):
            event = events[rows[i][4]]
            def covered(kind, lease):
                return any(v["start"] <= a and b <= v["end"] for v in access[kind, lease])
            return (not busy.intersection(event.resources) and
                    all(covered("owned", lease) for lease in event.reads + event.writes) and
                    all(covered("visible", lease) for lease in event.reads))

        for r, x in active.items():
            dst = out[r]
            for label in ("owned", "visible", "pending"):
                if x[label]:
                    dst[label] += dt
            state, reason, witness, pred = "unknown", None, set(), None
            if (x["unknown"] or (x["work"] and (x["wait"] or x["idle"] or x["blocked"]))
                    or (x["eligible"] and x["idle"] and (x["wait"] or x["blocked"]))):
                reason = "conflicting_or_unknown"
            elif x["work"]:
                state, witness = "work", x["work"]
                accepted[r] = {rows[i][4] for i in witness}
            elif x["wait"] or x["blocked"]:
                state = "blocked"
                reason = "explicit_wait" if x["wait"] else "blocked"
                witness = x["wait"] | x["blocked"]
            elif x["idle"] and x["eligible"]:
                witness = {i for i in x["eligible"] if usable(i)}
                if witness:
                    state = "eligible_idle"
            elif x["ready"]:
                holders = set()
                for i in x["ready"]:
                    conflicts = busy.intersection(events[rows[i][4]].resources)
                    if not conflicts:
                        state, witness = "eligible_idle", {i}
                        break
                    holders.update(rows[j][4] for q in conflicts for j in active[q]["work"])
                else:
                    state, reason, witness = "blocked", "resource_blocked", x["ready"]
                    if len(holders) == 1:
                        pred = next(iter(holders))
            elif x["dependency"]:
                state, reason, witness = "blocked", "dependency_blocked", x["dependency"]
            if reason in ("explicit_wait", "dependency_blocked", "resource_blocked"):
                dst[reason] += dt
            if witness and reason != "resource_blocked":
                preds = {rows[i][5] for i in witness}
                if len(preds) == 1:
                    pred = next(iter(preds))
            dst["ticks"][state] += dt
            cell = dict(state=state, reason=reason, predecessor=pred,
                        events=sorted({rows[i][4] for i in witness}),
                        causes=sorted({rows[i][6] for i in witness if rows[i][6]}))
            history = dst["intervals"]
            if history and history[-1]["attribution"] == cell:
                history[-1]["end"] = b
            else:
                history.append(dict(start=a, end=b, attribution=cell))
        if accepted:
            any_work += dt
        if len(accepted) > 1:
            multi_rail += dt
            # One operation may reserve several rails. Concurrency requires
            # two distinct event IDs on distinct rails, even in measured data.
            distinct = len(set().union(*accepted.values())) > 1
            if distinct:
                parallel += dt
            for r in accepted:
                out[r]["multi_rail"] += dt
                if distinct:
                    out[r]["overlap"] += dt
    return dict(evidence="modeled" if modeled else "observed", clock=clock,
                window=[lo, hi], wall=hi-lo, work_union=any_work, overlap=parallel, multi_rail=multi_rail,
                resources=out, events=timing, ownership=leases, unresolved=unresolved)


# packed-emitter · Codex GPT-6 · 01a2bfff-2bdd-7d91-a448-e3a175253fd0 · trial-r79
