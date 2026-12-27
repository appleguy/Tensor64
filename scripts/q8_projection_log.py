"""Account for SD lists around a full, unmodified 32,000-row PI sweep.

Retained slots are refreshed deliberately. Payloads are alternating file pages,
so descriptor IDs prove routing, not the performance of scattered expert LBAs.
"""
from collections import deque
from statistics import mean

import q8_pipe_log as pipe
from sc64_trace import MASK, fields, uint

PLAN = "PROJ,PLAN,arms=a0/b1/b2/a3,start_slot=19,jobs=63,stages=45/18,post=8"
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
    result = {k: v if k in ("phase", "case", "mode") else uint(v, 32) for k, v in data.items()}
    if any(result[k] != v for k, v in expect.items()):
        raise ValueError(f"incorrect PROJ {tag} identity or payload")
    return result


def descriptors(phase, lba):
    if phase == "prime":
        # Prime uses the old page in each physical slot, in write order.
        for slot, key in enumerate(PRIME_IDS):
            i = SLOTS.index(slot)
            yield slot, key, slot, lba+SOURCES[(i+(i < 57)) % 8], REPLACE+slot*PAGE
    elif phase == "cross":
        for i, (slot, key) in enumerate(zip(SLOTS, CROSS_IDS)):
            yield i, key, slot, lba+SOURCES[i % 8], REPLACE+slot*PAGE
    else:
        for i, key in enumerate(POST_IDS):
            yield i, key, i, lba+SOURCES[i], LANDING+i*PAGE


def _list(rows, number, phase, lba, first):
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
    desc = [_row(rows, "DESC", index=i, id=key, slot=slot, lba=source, cart=cart, **owner)
            for i, key, slot, source, cart in descriptors(phase, lba)]
    return dict(**plan, pieces=pieces, polls=polls, descriptors=desc,
                reads=polls[-1]["index"]+1, first_ready=polls[0]["head"]-first,
                stage=_elapsed(plan["stage0_lo"], plan["post_hi"]),
                seen=_elapsed(plan["post_hi"], t), drain=_elapsed(polls[0]["lo"], t))


def _arm(rows, case, n, lba):
    num = {"pass": n}
    b = n in (1, 2)
    prime = _list(rows, n, "prime", lba, 0)
    if b:
        choice = _row(rows, "CHOICE", "lo hi", phase="cross", count=57, **num)
        cross = _list(rows, n, "cross", lba, 19)
    else:
        choice = cross = None
    post_choice = _row(rows, "CHOICE", "lo hi", phase="post", count=8, **num)
    post = _list(rows, n, "post", lba, 82 if b else 19)
    checks = _row(rows, "CHECK", pages=71, lower=REPLACE-512, choices=1, bytes=1, **num)
    arm = _row(rows, "CASE", "confirm_lo confirm_hi start end total",
               case=("b" if b else "a")+str(n), ok=1, **num)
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
                post=post, checks=checks, costs=costs)


def _groups(lines):
    """Pin the transport records to their enclosing pass before dense verification."""
    dense, groups = [], []
    for line in lines:
        if line.startswith("PROJ,"):
            if not dense:
                raise ValueError("unanchored projection record")
            if not groups or groups[-1][0] != len(dense):
                groups.append((len(dense), deque()))
            groups[-1][1].append(line)
        else:
            dense.append(line)
    return dense, groups


def verify(lines):
    dense, groups = _groups(lines)
    result = pipe.verify(dense, full=True, resident=True, tuned=True, projection=True)
    physical = result["timing_usable"]
    if len(groups) != (6 if physical else 2):
        raise ValueError("wrong projection blocks")
    (at, rows), (last, final) = groups[0], groups[-1]
    if (not dense[at].startswith("Q8PIPE,LAYOUT,") or last != len(dense)-2 or
            rows.popleft() != PLAN):
        raise ValueError("incorrect projection plan placement")
    _row(final, "END", mode=result["mode"], cases=4 if physical else 0, errors=0)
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
        arms.append(_arm(rows, case, i, ext["file_lba"]))
        if rows:
            raise ValueError("unknown projection record")
    summary = {}
    for tag, group in (("a", (arms[0], arms[3])), ("b", (arms[1], arms[2]))):
        summary[tag] = {k: mean(row["costs"][k] for row in group) for k in group[0]["costs"]}
        summary[tag]["total"] = mean(row["total"] for row in group)
    summary["b_minus_a"] = {k: summary["b"][k]-v for k, v in summary["a"].items()}
    result.update(projection=arms, projection_summary=summary, extent=ext)
    return result
