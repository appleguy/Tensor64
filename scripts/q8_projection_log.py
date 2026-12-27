"""Account for SD lists around a full, unmodified 32,000-row PI sweep.

Retained slots are refreshed deliberately. Sources are either alternating
file pages or 63 distinct slices of a single file in two descriptor orders.
"""
from collections import deque
from statistics import mean

import q8_pipe_log as pipe
import q8_sd_engine as engine
import q8_sd_stream as stream
from sc64_trace import MASK, fields, uint

PLAN = "PROJ,PLAN,arms=a0/b1/b2/a3,start_slot=19,jobs=63,stages=45/18,post=8"
SCATTER = ("u0", "s1", "s2", "u3", "u4", "s5", "s6", "u7")
DISTINCT = PLAN.replace("a0/b1/b2/a3", "/".join(SCATTER))
RECORD = (0,1,0,1,1,0,1,0)
EXTENTS = "PROJ,SCATTER_PLAN,file_first=1792,file_end=17920,sectors=256,control=0x0b,record=01011010"
PAGE = 0x20000
REPLACE, LANDING = 0x02f20000, 0x03700000
SOURCES = (4896, 17136, 5152, 17392, 5408, 17648, 5664, 17904)
# Frozen fold 4 step 21. IDs and slot order come from the independent replay.
CROSS_IDS = (
    556, 200, 498, 288, 344, 90, 557, 201, 262, 264, 499, 169, 289, 91, 254, 340,
    345, 30, 178, 174, 450, 222, 263, 384, 265, 330, 130, 348, 31, 179, 255, 341,
    44, 175, 120, 296, 451, 223, 385, 506, 331, 558, 118, 131, 349, 478, 286, 350,
    45, 121, 158, 297, 428, 84, 420, 434, 226, 406, 11, 56, 70, 465, 354)
REFRESH = (56, 37, 2, 24, 28, 41)
SLOTS = tuple(i for i in range(63) if i not in REFRESH) + REFRESH
POST_IDS = (8, 9, 14, 15, 18, 19, 46, 47)
PRIME_IDS = (444, 564, 56, 518, 298, 416, 280, 469, 184, 565, 358, 57, 445,
             40, 98, 185, 519, 256, 299)


def _elapsed(a, b):
    delta = (b-a) & MASK
    if delta >= 1 << 31:
        raise ValueError("projection event out of order")
    return delta


def _row(rows, tag, keys="", **expect):
    parts = rows.popleft().split(",") if rows else []
    if parts[:2] != ["PROJ", tag]:
        raise ValueError(f"expected PROJ {tag}")
    data = fields(parts[2:])
    if set(data) != set(keys.split()) | set(expect):
        raise ValueError(f"incorrect PROJ {tag} fields")
    result = {k: v if k in ("phase", "case", "mode", "policy") else uint(v, 32) for k, v in data.items()}
    if any(result[k] != v for k, v in expect.items()):
        raise ValueError(f"incorrect PROJ {tag} identity or payload")
    return result


def descriptors(phase, lba, policy=None):
    if policy:
        # Recompute ID ranks independently of the guest's nested loop.
        rank = {key: i for i, key in enumerate(sorted(CROSS_IDS))}
    if phase == "prime":
        # Prime uses the old page in each physical slot, in write order.
        for slot, key in enumerate(PRIME_IDS):
            i = SLOTS.index(slot)
            source = lba+SOURCES[(i+(i < 57)) % 8]
            if policy:
                # Replacements choose A0 unless its bytes already equal
                # this file slice, in which case the firmware uses F0.
                source = (lba+SOURCES[0], lba+SOURCES[1]) if i < 57 else lba+1792+256*rank[CROSS_IDS[i]]
            yield slot, key, slot, source, REPLACE+slot*PAGE
    elif phase == "cross":
        slots = dict(zip(CROSS_IDS,SLOTS))
        for i, key in enumerate(sorted(CROSS_IDS) if policy == "s" else CROSS_IDS):
            slot = slots[key]
            source = lba+(1792+256*rank[key] if policy else SOURCES[i % 8])
            yield i, key, slot, source, REPLACE+slot*PAGE
    else:
        for i, key in enumerate(POST_IDS):
            yield i, key, i, lba+SOURCES[i], LANDING+i*PAGE


def _list(rows, number, phase, lba, first, policy=None):
    jobs = {"prime": 19, "cross": 63, "post": 8}[phase]
    tail = first + jobs
    owner = {"pass": number, "phase": phase}
    plan = _row(rows, "LIST", "stage0_lo stage0_hi stage1_lo stage1_hi post_lo post_hi",
                first=first, tail=tail, **owner)
    pieces = [min(jobs, 64-first % 64)]
    if pieces[0] < jobs:
        pieces.append(jobs-pieces[0])
    elif plan["stage1_lo"] or plan["stage1_hi"]:
        raise ValueError("unexpected split list")
    t = plan["stage0_lo"]
    for name in [f"stage{i}" for i in range(len(pieces))] + ["post"]:
        lo, hi = plan[name+"_lo"], plan[name+"_hi"]
        _elapsed(t, lo)
        if not _elapsed(lo, hi):
            raise ValueError("empty projection transfer bracket")
        t = hi
    polls = []
    previous = first
    while True:
        p = _row(rows, "POLL", "index lo hi raw head", **owner)
        raw, head = p["raw"], p["head"]
        wrap_head = first + (((raw >> 16)-first) & 63)
        done = head == tail and not raw & 0x8000
        # The recorder keeps poll 0, advances and final idle, omitting retries.
        if (raw >> 30 != 2 or raw & 63 != tail & 63 or head != wrap_head or
                not previous <= head <= tail or not _elapsed(p["lo"], p["hi"]) or
                (not polls and p["index"] != 0) or
                (polls and (p["index"] <= polls[-1]["index"] or (head == previous and not done)))):
            raise ValueError("illegal projection HEAD sequence")
        _elapsed(t, p["lo"])
        previous, t = head, p["hi"]
        polls.append(p)
        if done:
            break
    desc = []
    for i, key, slot, source, cart in descriptors(phase, lba, policy):
        data = _row(rows, "DESC", "lba", index=i, id=key, slot=slot, cart=cart, **owner)
        if data["lba"] not in (source if isinstance(source, tuple) else (source,)):
            raise ValueError("incorrect PROJ DESC source")
        desc.append(data)
    return dict(**plan, pieces=pieces, polls=polls, descriptors=desc,
                reads=polls[-1]["index"]+1, first_ready=polls[0]["head"]-first,
                stage=_elapsed(plan["stage0_lo"], plan["post_hi"]),
                seen=_elapsed(plan["post_hi"], t), drain=_elapsed(polls[0]["lo"], t))


def _scatter_profile(cap, origin, release):
    """Keep intrinsic recording times independent of clock alignment.

    Two widely separated Count brackets may fail to intersect. Never move
    either bracket. A complete span on the recorder clock can still be
    compared to another such span without placing edges on the CPU clock.
    """
    marks = [(i,e.ns,e.value) for i,e in enumerate(cap.events) if e.kind == 4]
    if marks and marks[0][0] == 0 and marks[0][2] == 0:
        marks = marks[1:]
    if [m[2] for m in marks] != list(engine.TAGS):
        raise ValueError("wrong scatter arm or markers")
    trace = stream._watch_profile(cap, origin, release)
    # Preserve all problems and the ordinary cross-clock usability decision.
    # This extra field describes only a complete, idle-to-idle local trace.
    if trace["problems"] and not (len(trace["problems"]) == 1 and
                                   "disjoint marker brackets" in trace["problems"][0]):
        return trace
    dma, dat = (trace[k]["pulses_ns"] for k in ("dma","dat"))
    if len(dma) != 63 or len(dat) != 63:
        raise ValueError("incomplete scatter trace")
    opened, closed = marks[0][1], marks[1][1]
    end = opened
    times = []
    for (a,b), (c,d) in zip(dma,dat,strict=True):
        start, finish = min(a,c), max(b,d)
        if not end <= start or max(a,c) >= min(b,d) or finish > closed:
            raise ValueError("ambiguous scatter job")
        times.append([start-opened,finish-opened])
        end = finish
    trace["recorder"] = dict(open_ns=opened,close_ns=closed,from_open_ns=times)
    return trace


def _watch(rows, n, order, cross):
    name = SCATTER[n]
    watch = _row(rows, "WATCH", "arm_lo arm_hi snap_lo snap_hi reg events",
                 on=RECORD[n], stable=1, clear=1, ok=1, jobs=63*RECORD[n], **{"pass": n})
    marks = [engine._pop(rows), engine._pop(rows)]
    opened, closed = [engine._mark(line, name, tag) for line, tag in zip(marks, engine.TAGS)]
    for a,b in ((order["hi"],watch["arm_lo"]), (watch["arm_hi"],opened[0]),
                (opened[1],cross["stage0_lo"]), (cross["polls"][-1]["hi"],closed[0]),
                (closed[1],watch["snap_lo"])):
        _elapsed(a,b)
    if not all(_elapsed(a,b) for a,b in (opened,closed,(watch["arm_lo"],watch["arm_hi"]),
                                        (watch["snap_lo"],watch["snap_hi"]))):
        raise ValueError("empty scatter marker or recorder bracket")
    detail = dict(watch=watch, opened=opened, closed=closed)
    if not watch["on"]:
        if watch["reg"] != 0x800 or watch["events"]:
            raise ValueError("unexpected trace in off-clock control")
        return detail
    if not 0 < watch["events"] < 2560 or watch["reg"] != 0x8800+2*watch["events"]:
        raise ValueError("lost or incomplete projection trace")
    # Keep poll-end observations and raw media edges on separate clocks.
    origin = cross["post_lo"]
    bounds = {"observed_lo_ticks": [], "observed_ticks": []}
    for p in cross["polls"]:
        count = p["head"]-cross["first"]-len(bounds["observed_ticks"])
        for key, field in (("observed_lo_ticks","lo"),("observed_ticks","hi")):
            bounds[key].extend([_elapsed(origin,p[field])]*count)
    trace = engine._trace(rows,marks,dict(watch,case=name,start=origin),bounds,
                          _scatter_profile,control=0x0b)
    if trace["declared"] != watch["events"] or trace["lost"] or trace["full"]:
        raise ValueError("inconsistent or saturated scatter snapshot")
    if not trace["problems"] and len(trace["jobs"]) != 63:
        raise ValueError("missing scatter media endpoints")
    detail["trace"] = trace
    return detail


def _arm(rows, case, n, lba, scatter=False):
    num = {"pass": n}
    b = scatter or n in (1, 2)
    policy = SCATTER[n][0] if scatter else None
    extra = {}
    prime = _list(rows, n, "prime", lba, 0, policy)
    if b:
        choice = _row(rows, "CHOICE", "lo hi", phase="cross", count=57, **num)
        if scatter:
            order = extra["order"] = _row(rows,"ORDER","lo hi",policy=policy,**num)
            _elapsed(choice["hi"],order["lo"])
            if not _elapsed(order["lo"],order["hi"]):
                raise ValueError("empty order bracket")
        cross = _list(rows, n, "cross", lba, 19, policy)
    else:
        choice = cross = None
    post_choice = _row(rows, "CHOICE", "lo hi", phase="post", count=8, **num)
    post = _list(rows, n, "post", lba, 82 if b else 19)
    if scatter:
        extra.update(_watch(rows,n,order,cross))
    checks = _row(rows, "CHECK", pages=71, lower=REPLACE-512, choices=1, bytes=1, **num)
    arm = _row(rows, "CASE", "confirm_lo confirm_hi start end total",
               case=SCATTER[n] if scatter else ("b" if b else "a")+str(n), ok=1, **num)
    if scatter:
        _elapsed(extra["watch"]["snap_hi"], arm["confirm_lo"])
    start, end = arm["start"], arm["end"]
    merge = case["global"]["hi"]
    _elapsed(case["activation"]["hi"], prime["stage0_lo"])
    _elapsed(prime["polls"][-1]["hi"], start)
    if b:
        if choice["lo"] != start or not _elapsed(start, choice["hi"]):
            raise ValueError("missing measured cross choice")
        _elapsed(choice["hi"], cross["stage0_lo"])
        _elapsed(cross["post_hi"], case["start"])
        _elapsed(merge, cross["polls"][0]["lo"])
        _elapsed(cross["polls"][-1]["hi"], arm["confirm_lo"])
    else:
        _elapsed(merge, arm["confirm_lo"])
    _elapsed(arm["confirm_lo"], arm["confirm_hi"])
    _elapsed(arm["confirm_hi"], post_choice["lo"])
    _elapsed(post_choice["hi"], post["stage0_lo"])
    if (end != post["polls"][-1]["hi"] or _elapsed(start, end) != arm["total"] or
            not _elapsed(post_choice["lo"], post_choice["hi"]) or
            (case["global"]["winner"], case["global"]["value_bits"]) != (15, 0x42c975fc)):
        raise ValueError("projection terminal or confirmation mismatch")
    # A contiguous wall decomposition. Overlapped media service is never added.
    costs = dict(before=_elapsed(start, case["start"]), sweep=case["total"],
                 merge=_elapsed(case["end"], merge), observe=_elapsed(merge, arm["confirm_lo"]),
                 confirmed=_elapsed(arm["confirm_lo"], end))
    if sum(costs.values()) != arm["total"]:
        raise ValueError("projection phases fail to partition wall")
    return dict(**arm, prime=prime, choose=choice, cross=cross, next_choice=post_choice,
                post=post, checks=checks, costs=costs, **extra)


def _groups(lines, scatter=False):
    """Pin the transport records to their enclosing pass before dense verification."""
    dense, groups = [], []
    for line in lines:
        if line.startswith("PROJ,") or (scatter and line.startswith(("MARK,", "TRC,", "TE "))):
            if not dense:
                raise ValueError("unanchored projection record")
            if not groups or groups[-1][0] != len(dense):
                groups.append((len(dense), deque()))
            groups[-1][1].append(line)
        else:
            dense.append(line)
    return dense, groups


def verify(lines, *, scatter=False):
    dense, groups = _groups(lines,scatter)
    result = pipe.verify(dense, full=True, resident=True, tuned=True, projection=True,scatter=scatter)
    physical = result["timing_usable"]
    passes = 8 if scatter else 4
    if len(groups) != (passes+2 if physical else 2):
        raise ValueError("wrong projection blocks")
    (at, rows), (last, final) = groups[0], groups[-1]
    if (not dense[at].startswith("Q8PIPE,LAYOUT,") or last != len(dense)-2 or
            rows.popleft() != (DISTINCT if scatter else PLAN)):
        raise ValueError("incorrect projection plan placement")
    if scatter and engine._pop(rows) != EXTENTS:
        raise ValueError("incorrect scatter source or recording plan")
    _row(final, "END", mode=result["mode"], cases=passes if physical else 0, errors=0)
    result.pop("saved")  # Four identical compute orders have no order contrast.
    if not physical:
        if list(rows) != ["PROJ,UNSUPPORTED,reason=sc64_signature"] or final:
            raise ValueError("unexpected projection fallback")
        return result
    ext = _row(rows, "EXTENT", "file_lba", end_sector=18160, replace=REPLACE,
               landing=LANDING, limit=0x03800000)
    if rows or final or not 0 < ext["file_lba"] <= 2**32-ext["end_sector"]:
        raise ValueError("bad projection extent")
    arms = []
    for i, (case, (at, rows)) in enumerate(zip(result["cases"], groups[1:-1])):
        if not dense[at].startswith(f"Q8PIPE,CASE,pass={i},"):
            raise ValueError("unmatched projection pass")
        arms.append(_arm(rows, case, i, ext["file_lba"],scatter))
        if rows:
            raise ValueError("unknown projection record")
    if scatter:
        primed = {tuple(t["lba"] for t in a["prime"]["descriptors"]) for a in arms}
        if len(primed) != 1:
            raise ValueError("scatter prime changed across arms")
        result.update(projection=arms,extent=ext,trace_usable=all(
            not a["trace"]["problems"] for a in arms if a["watch"]["on"]))
        return result
    summary = {}
    for tag, group in (("a", (arms[0], arms[3])), ("b", (arms[1], arms[2]))):
        summary[tag] = {k: mean(row["costs"][k] for row in group) for k in group[0]["costs"]}
        summary[tag]["total"] = mean(row["total"] for row in group)
    summary["b_minus_a"] = {k: summary["b"][k]-v for k, v in summary["a"].items()}
    result.update(projection=arms, projection_summary=summary, extent=ext)
    return result
