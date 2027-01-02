"""Ties window solves to the whole reply: one stretch of a whole plan at a time gets every order and start time free, and its
true times go back into the plan. Works on any jobs of window.py.

In a stretch, jobs that started before it keep their times. Jobs after it keep their order and distances and move earlier
together, by as much as the stretch allows. CP-SAT looks for the largest move and bounds it. So every step is a legal plan of
the whole reply, never longer than the one before, and a stretch that is proven to give nothing says so."""
import multiprocessing
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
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


def merged(jobs, start, moves, pages, room):
    """(jobs, starts, which moves were taken): the plan with the moves of several stretches, each found with the rest as it was.

    Two moves can want the same page or wait for each other, so the plan is made legal again, and counts only if it is
    checked and shorter. If all of them together fail, each half is tried, down to single ones."""
    if not moves:
        return jobs, start, []
    new = dict(start)
    for _, inner, after, gain in moves:
        for name, by in inner.items():
            new[name] += by
        for name in after:
            new[name] -= gain
    try:
        trial = kept(jobs, shifted(jobs, jobs, new))
    except (KeyError, ValueError):                   # One move put a job before what it waits for.
        trial = None
    if trial is not None and length(*trial) < length(jobs, start) and not check(*trial, pages, room):
        return *trial, [move[0] for move in moves]
    if len(moves) == 1:
        return jobs, start, []
    half = len(moves) // 2
    jobs, start, first = merged(jobs, start, moves[:half], pages, room)
    jobs, start, second = merged(jobs, start, moves[half:], pages, room)
    return jobs, start, first + second


_plan = None                                         # what the processes of a round share


def _share(*plan):
    global _plan
    _plan = plan


def _stretch(at, lo, hi, seconds, workers, until):
    jobs, start, pages, room = _plan
    left = seconds if until is None else min(seconds, until - time.time())
    if left <= 0:
        return None
    new, gain, most, proven = freed(jobs, start, pages, room, lo, hi, seconds=left, workers=workers, name=f"link {at}")
    first = lambda n: start[jobs[n]["after"][0]] if "at" in jobs[n] else start[n]
    inner = {n: new[n] - start[n] for n in jobs if lo <= first(n) < hi and new[n] != start[n]} if gain else {}
    after = [n for n in jobs if first(n) >= hi] if gain else []
    return dict(at_ms=lo / 1e6, gain_ms=gain / 1e6, most_ms=most / 1e6, proven=proven, taken=False), (at, inner, after, gain)


def linked(jobs, start, pages, room, *, size=250, seconds=20, total=None, workers=None, each=4, log=None):
    """A whole plan improved stretch by stretch, each of about `size` jobs, until a full round gains nothing or `total` seconds
    are gone. A round has two halves, the second half a stretch further on. Stretches of one half do not overlap, so they are
    solved at the same time, `each` threads apiece, and their moves are put together. Returns dict(jobs, starts, ms, was_ms,
    rounds, windows, proven_windows, settled)."""
    workers = workers or os.cpu_count()
    was, until, rounds, settled_, rows = length(jobs, start), None if total is None else time.time() + total, 0, False, []
    while not settled_ and (until is None or time.time() < until):
        before, rows, whole = length(jobs, start), [], True
        rounds += 1
        for offset in (0, max(1, size // 2)):
            order = sorted((start[n], n) for n, job in jobs.items() if "at" not in job)
            cuts = sorted({order[at][0] for at in range(offset, len(order), size)} | ({0} if not offset else set())) + [length(jobs, start) + 1]
            todo = [(at, lo, hi, seconds, each, until) for at, (lo, hi) in enumerate(zip(cuts, cuts[1:]))]
            most = max(1, min(workers // each, len(todo)))
            if most == 1:
                _share(jobs, start, pages, room)
                found = [_stretch(*row) for row in todo]
            else:
                with ProcessPoolExecutor(most, mp_context=multiprocessing.get_context("spawn"), initializer=_share,
                                         initargs=(jobs, start, pages, room)) as pool:
                    found = list(pool.map(_stretch, *zip(*todo)))
            whole = whole and None not in found
            found = [row for row in found if row]
            jobs, start, took = merged(jobs, start, [move for _, move in found if move[3] > 0], pages, room)
            for row, move in found:
                row["taken"] = move[0] in took
                rows.append(row)
            if log:
                log(f"round {rounds}, {len(found)} of {len(todo)} stretches, {sum(row['proven'] for row, _ in found)} proven, {len(took)} moves taken: {length(jobs, start) / 1e6:.2f} ms")
        settled_ = whole and length(jobs, start) >= before
    return dict(jobs=jobs, starts=start, ms=length(jobs, start) / 1e6, was_ms=was / 1e6, rounds=rounds, windows=len(rows),
                proven_windows=sum(row["proven"] for row in rows), settled=settled_, last_round=rows)
