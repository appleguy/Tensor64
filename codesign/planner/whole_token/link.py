"""Ties window solves to the whole reply: one stretch of a whole plan at a time gets every order and start time free, and its
true times go back into the plan. Works on any jobs of window.py.

In a stretch, jobs that started before it keep their times. Jobs after it keep their order and distances and move earlier
together, by as much as the stretch allows. CP-SAT looks for the largest move and bounds it. So every step is a legal plan of
the whole reply, never longer than the one before, and a stretch that is proven to give nothing says so."""
import time
from collections import defaultdict
from window import LANES, beside, check, extras, loaded, longer, shifted, users


def length(jobs, start):
    return max(start[name] + job["ns"] for name, job in jobs.items())


def freed(jobs, start, pages, room, lo, hi, *, seconds=None, workers=None, name="link"):
    """(starts, ns gained, most ns this stretch could gain, proven): jobs that start in [lo, hi) are free.

    The bound holds for the other jobs as they are: a plan that changes them too may gain more."""
    from ortools.sat.python import cp_model
    from proven import solve
    first = lambda n: start[jobs[n]["after"][0]] if "at" in jobs[n] else start[n]   # a piece belongs to its read
    when = {n: -1 if first(n) < lo else 0 if first(n) < hi else 1 for n in jobs}
    inner = [n for n, k in when.items() if k == 0]
    end = lambda n: start[n] + jobs[n]["ns"]
    if not inner:
        return dict(start), 0, 0, True
    early = max([end(n) for n, k in when.items() if k < 0], default=lo)
    close = max([early, *map(end, inner)] + [hi] * any(k > 0 for k in when.values()))   # after this the plan is the old one, only earlier
    model = cp_model.CpModel()
    move = model.new_int_var(0, close - max(lo, early), "move")     # what already runs must be over by then too
    begin = {n: model.new_int_var(lo, close, n) for n in inner}
    at = lambda n: start[n] if when[n] < 0 else begin[n] if when[n] == 0 else start[n] - move
    done = lambda n: at(n) + jobs[n]["ns"]
    lanes, held = defaultdict(list), dict(page=[], space=[])
    model.add_hint(move, 0)
    last_before, next_after = dict.fromkeys(LANES, 0), {}
    for n, job in jobs.items():
        for lane in job["lanes"]:
            if when[n] < 0:
                last_before[lane] = max(last_before[lane], end(n))
            elif when[n] > 0:
                next_after[lane] = min(next_after.get(lane, start[n]), start[n])
    for lane, value in next_after.items():
        model.add(value - move >= last_before[lane])
    for n in inner:
        job = jobs[n]
        model.add_hint(begin[n], start[n])
        model.add(done(n) <= close - move)
        for other in job["after"]:
            if "at" in job:
                model.add(begin[n] == at(other) + job["at"])
            else:
                model.add(begin[n] >= done(other))
        for lane in job["lanes"]:
            lanes[lane].append(model.new_fixed_size_interval_var(begin[n], job["ns"], n))
            model.add(begin[n] >= last_before[lane])
            if lane in next_after:
                model.add(done(n) <= next_after[lane] - move)
    for spans in lanes.values():
        model.add_no_overlap(spans)
    slack = None                                     # how far the rest can move for what it waits for outside the stretch
    for n, job in jobs.items():
        if when[n] > 0 and "at" not in job:
            for other in job["after"]:
                if when[other] == 0:
                    model.add(start[n] - move >= done(other))
                elif when[other] < 0:
                    slack = min(start[n] - end(other), close if slack is None else slack)
    if slack is not None:
        model.add(move <= slack)
    far = close + 1
    for n, job in jobs.items():
        if "until" not in job and "stays" not in job:
            continue
        kind, size = ("page", 1) if job["lanes"] == ("SD",) else ("space", job["space"])
        if "stays" in job:
            if start[n] < close:
                stop = model.new_int_var(far, far, "")
                held["space"].append((model.new_interval_var(at(n), model.new_int_var(0, far, ""), stop, n + " stays"), size))
            continue
        until = users(job)
        gone = max(map(end, until))
        if gone <= lo and all(when[x] < 0 for x in until) or start[n] >= close:
            continue
        stop = model.new_int_var(0, max(gone, close), n + " free")
        model.add_hint(stop, gone)
        for x in until:
            model.add(stop >= done(x))
        span = model.new_int_var(0, max(gone, close), n + " held")
        model.add_hint(span, gone - start[n])
        held[kind].append((model.new_interval_var(at(n), span, stop, n + " hold"), size))
    for kind, most in (("page", pages), ("space", room)):
        if held[kind]:
            model.add_cumulative([span for span, _ in held[kind]], [size for _, size in held[kind]], most)
    model.maximize(move)
    solver, status = solve(model, name, seconds=seconds, workers=workers)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return dict(start), 0, close - lo, False
    gain = solver.value(move)
    new = {n: start[n] if k < 0 else solver.value(begin[n]) if k == 0 else start[n] - gain for n, k in when.items()}
    return new, gain, round(solver.best_objective_bound), status == cp_model.OPTIMAL


def kept(jobs, start):
    """(jobs, starts) where work beside transfers and program loads have the time they need again after starts changed."""
    old, jobs = jobs, loaded(jobs, start)
    if jobs is not old:
        start = shifted(jobs, old, start)
    most = extras(jobs)
    for turn in range(12):
        need = beside(jobs, start)[0] if most else {}
        grown = {n: min(need[n] + most[n] // 50, jobs[n].get("plain", jobs[n]["ns"]) + most[n]) for n in most if need.get(n, 0) > jobs[n]["ns"]}
        if not grown:
            return jobs, start
        old, jobs = jobs, longer(jobs, grown)
        start = shifted(jobs, old, start)
    return None


def linked(jobs, start, pages, room, *, size=250, seconds=20, total=None, workers=None, log=None):
    """A whole plan improved stretch by stretch, each of about `size` jobs and half over the one before, until a full round
    gains nothing or `total` seconds are gone. Returns dict(jobs, starts, ms, was_ms, rounds, windows, proven_windows, settled)."""
    was, clock, rounds, settled_ = length(jobs, start), time.time(), 0, False
    rows = []
    while not settled_:
        before, at, rows = length(jobs, start), 0, []
        rounds += 1
        while True:
            order = sorted((start[n], n) for n, job in jobs.items() if "at" not in job)
            if at >= len(order) or total and time.time() - clock > total:
                break
            lo, hi = order[at][0], order[at + size][0] if at + size < len(order) else length(jobs, start) + 1
            new, gain, most, proven = freed(jobs, start, pages, room, lo, max(hi, lo + 1), seconds=seconds, workers=workers, name=f"link {rounds}.{at}")
            new = shifted(jobs, jobs, new)           # Close what the move opened up.
            trial = kept(jobs, new)
            took = trial is not None and length(*trial) < length(jobs, start) and not check(*trial, pages, room)
            rows.append(dict(at_ms=lo / 1e6, gain_ms=gain / 1e6, most_ms=most / 1e6, proven=proven, taken=took))
            if took:
                jobs, start = trial
            if log:
                log(f"round {rounds}, {lo / 1e6:.0f} ms: {length(jobs, start) / 1e6:.2f} ms, gain {gain / 1e6:.3f} of at most {most / 1e6:.3f}{'' if proven else ', stopped on time'}")
            at += max(1, size // 2)
        if total and time.time() - clock > total:
            break
        settled_ = length(jobs, start) >= before
    return dict(jobs=jobs, starts=start, ms=length(jobs, start) / 1e6, was_ms=was / 1e6, rounds=rounds, windows=len(rows),
                proven_windows=sum(row["proven"] for row in rows), settled=settled_, last_round=rows)
