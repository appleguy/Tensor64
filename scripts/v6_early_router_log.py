"""Replay resident V6E router and V6L matched layout records."""
from collections import deque

from sc64_trace import fields, uint


END = "V6E,END,cases=24,errors=0"
BOOT = dict(build="v6early28", memory=8388608, schema=1, cases=24)
PLAN = dict(arms="soosossopppp", rows=24, cols=768, be_bytes=76800, early_k=8, post_k=4)
LAYOUT_END = "V6L,END,cases=48,errors=0"
LAYOUT_BOOT = dict(build="v6layout28", memory=8388608, schema=1, cases=48)
LAYOUT_PLAN = dict(arms="arebsppsberaarebsppsbera", rows=24, cols=768, weight_bytes=76800,
                   early_k=8, post_k=4)
RANKS = {"regular": (16, 17, 11, 10, 6, 7, 15, 18), "ties": tuple(range(8))}


def read(rows, prefix, tag, keys):
    parts = rows.popleft().split(",") if rows else []
    values = fields(parts[2:])
    if parts[:2] != [prefix, tag] or list(values) != keys.split():
        raise ValueError(f"missing or invalid {prefix} {tag}")
    return {k: v if k in ("build", "fixture", "arms", "arm", "rank") else uint(v, 32)
            for k, v in values.items()}


def sample(rows, prefix, i, fixture, arm, previous, k, post):
    case = read(rows, prefix, "CASE", "id fixture arm k cold norm scores select prob wall")
    if (case["id"], case["fixture"], case["arm"], case["k"], case["cold"]) != (i, fixture, arm, k, 1):
        raise ValueError(f"wrong {prefix} fixture, arm, k or cache condition at {i}")
    stamp = read(rows, prefix, "STAMP", "id start norm_end scores_end select_end end")
    # Rebase the raw Count values once. Only the post-router arm takes
    # a fifth timestamp. The other arms return select_end as end.
    norm, scores, select, wall = ((stamp[key] - stamp["start"]) % 2**32
                                  for key in ("norm_end", "scores_end", "select_end", "end"))
    if (stamp["id"] != i or not 0 < norm < scores < select <= wall < 2**31
            or (wall > select) != post
            or previous is not None and not 0 < (stamp["start"] - previous) % 2**32 < 2**31):
        raise ValueError(f"wrong {prefix} endpoint order at {i}")
    if (case["norm"], case["scores"], case["select"], case["prob"], case["wall"]) != (
            norm, scores-norm, select-scores, wall-select, wall):
        raise ValueError(f"{prefix} stages disagree with raw Count at {i}")
    check = read(rows, prefix, "CHECK", "id rank norm_bad score_bad rank_bad prob_bad ok")
    ranks = "/".join(map(str, RANKS[fixture][:k]))
    if check != dict(id=i, rank=ranks, norm_bad=0, score_bad=0, rank_bad=0, prob_bad=0, ok=1):
        raise ValueError(f"{prefix} normalization, score, order or probability failure at {i}")
    return dict(case, stamp=stamp, check=check)


def verify(lines, *, layout=False):
    # The letter s is an early score in V6E and a post-router score in V6L.
    prefix, expected_boot, expected_plan, post_arms, terminal = (
        ("V6L", LAYOUT_BOOT, LAYOUT_PLAN, "bsp", LAYOUT_END) if layout else
        ("V6E", BOOT, PLAN, "p", END))
    rows = deque(lines)
    boot = read(rows, prefix, "BOOT", "build memory schema cases")
    plan = read(rows, prefix, "PLAN", " ".join(expected_plan))
    cal = read(rows, prefix, "CAL", "min max")
    if boot != expected_boot or plan != expected_plan or not 0 < cal["min"] <= cal["max"] < 2**31:
        raise ValueError(f"wrong {prefix} boot, plan or calibration")
    cases = []
    for fixture in RANKS:
        for arm in plan["arms"]:
            previous = cases[-1]["stamp"]["end"] if cases else None
            post = arm in post_arms
            k = plan["post_k" if post else "early_k"]
            cases.append(sample(rows, prefix, len(cases), fixture, arm, previous, k, post))
    if list(rows) != [terminal]:
        raise ValueError(f"incomplete or extra {prefix} records")
    return dict(boot=boot, plan=plan, cal=cal, cases=cases, terminal=terminal,
                timing_usable=False, units="Count")


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.66 and .70
