"""Conditional tick ceilings for a checked warm token. No guest policy changes."""
from collections import defaultdict
from graphlib import TopologicalSorter
from codesign.tick_e2e import token_cpsat, whole_token
from codesign.tick_e2e.verify_schedule import Interval


def _floor(token, *, fixed, outer=False, switches=(), stamps=None, moves=()):
    """Dependency longest path and release/work/tail on each exclusive resource."""
    deps, _ = token_cpsat._edges(token.model.graph, switches)
    t = token.witness
    dur = {k: v.end - v.start for k, v in t.items()}
    if outer:
        for i, (name, plan, _) in enumerate(token.streams):
            cut = token.cuts[name]
            # Transport after its own publication, independently of prior drain.
            # Retain all admissions, aliases, and ordered consumers.
            for e in plan.graph.events:
                if not e.prerequisites:
                    root = deps[f"{i}/{e.id}"]
                    root.discard(cut.previous)
                    root.add(cut.admission)
            deps[cut.first_use].add(cut.previous)
    # Preserve arcs entailed by both switch choices, even when their direct
    # versions were conditional. Only local reachability is needed.
    for switch in switches:
        for a, b in switch.early:
            starts = {v for u, v in switch.serial if u == a}
            if not starts:
                continue
            frontier = {b}
            for _ in range(4):  # READY -> arm -> issue -> join
                if frontier & starts:
                    deps[b].add(a)
                    break
                frontier = {v for k in frontier for v in deps[k]}
    claims = defaultdict(list)
    for e in token.model.graph.events:
        if dur[e.id]:
            for r in e.resources:
                claims[r].append(e.id)
    if fixed:
        for rail, group in claims.items():
            for a, b in token_cpsat.fifo_pairs(group, t, (moves or switches) if rail=="cpu" else ()):
                deps[b].add(a)
    order = tuple(TopologicalSorter(deps).static_order())
    earliest, tail = {}, dict.fromkeys(order, 0)
    for k in order:
        earliest[k] = max((earliest[a]+dur[a] for a in deps[k]), default=0)
    for k in reversed(order):
        for a in deps[k]:
            tail[a] = max(tail[a], dur[k]+tail[k])
    path = max(earliest[k]+dur[k] for k in order)
    work = {}
    for resource, group in claims.items():
        # Every suffix by release time requires its total service and at least
        # the smallest remaining tail, regardless of the resource permutation.
        remaining = 0
        end = path
        best = 0
        for k in sorted(group, key=earliest.get, reverse=True):
            end = min(end, tail[k])
            remaining += dur[k]
            best = max(best, earliest[k]+remaining+end)
        work[resource] = best
    lower = max(path, max(work.values(), default=0))
    if not outer and fixed and not switches:
        stamp = {k: Interval(earliest[k], earliest[k]+dur[k]) for k in order}
        if stamps is not None:
            stamps.update(stamp)
        if token.verify(stamp) != lower:
            raise ValueError("fixed resource chain replay disagrees")
    return dict(floor=lower, path=path, work=work)


def report(token, *, switches=()):
    """Inputs must be fixed waves with closed cuts in verified execution order."""
    if not all(c.closed for c in token.cuts.values()):
        raise ValueError("start with closed cuts")
    baseline = token.verify(token.witness)
    eligible, previous = [], False
    for name, plan, owner in token.streams:
        resident = not plan.traffic.sd_calls and all(t.mode == "cart_hit" for t in plan.transfers)
        if previous and resident and token.cuts[name].admission != token.cuts[name].previous:
            eligible.append(name)
        previous = resident
    opened = whole_token.join(token.streams, after=token.after, sp_dma=token.sp_dma, advance=eligible)
    rows, cuts = {}, {}
    switches = tuple(switches)
    for label, model in (("closed", token), ("resident", opened), ("outer", token)):
        for fixed in (True, False):
            stamps = {}
            row = _floor(model, fixed=fixed, outer=label=="outer", stamps=stamps)
            if switches:
                loose = _floor(model, fixed=fixed, outer=label=="outer", switches=switches)
                row["max_gain_including_mask_changes"] = baseline-loose["floor"]
            if stamps:
                cuts[label] = {name: stamps[c.done].end-stamps[c.previous].end
                               for name,c in model.cuts.items()}
            row["max_gain"] = baseline-row["floor"]
            if row["max_gain"] < 0 or (switches and
                    row["max_gain_including_mask_changes"] < row["max_gain"]):
                raise ValueError("invalid incumbent")
            rows[label+("_fixed" if fixed else "_free")] = row
    spans = {k: cuts["closed"][k]-cuts["resident"][k] for k in token.cuts}
    return dict(incumbent=baseline, eligible=eligible, markers=len(token.markers),
                span_reduction=spans, rows=rows)


# Author · Codex GPT-6 program_generalization · 01a2c377-692a-7e12-80d1-82a74a42227d · trial-r79.1
