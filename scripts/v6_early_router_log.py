"""Replay V6E resident pre-attention and post-attention router records."""
from collections import deque

from sc64_trace import fields, uint


END = "V6E,END,cases=24,errors=0"
BOOT = dict(build="v6early28", memory=8388608, schema=1, cases=24)
PLAN = dict(arms="soosossopppp", rows=24, cols=768, be_bytes=76800, early_k=8, post_k=4)
RANKS = {"regular": (16, 17, 11, 10, 6, 7, 15, 18), "ties": tuple(range(8))}


def read(rows, tag, keys):
    parts = rows.popleft().split(",") if rows else []
    values = fields(parts[2:])
    if parts[:2] != ["V6E", tag] or list(values) != keys.split():
        raise ValueError(f"missing or invalid V6E {tag}")
    return {k: v if k in ("build", "fixture", "arms", "arm", "rank") else uint(v, 32)
            for k, v in values.items()}


def sample(rows, i, fixture, arm, previous):
    case = read(rows, "CASE", "id fixture arm k cold norm scores select prob wall")
    k = PLAN["post_k" if arm == "p" else "early_k"]
    if (case["id"], case["fixture"], case["arm"], case["k"], case["cold"]) != (i, fixture, arm, k, 1):
        raise ValueError(f"wrong V6E fixture, arm, k or cache condition at {i}")
    stamp = read(rows, "STAMP", "id start norm_end scores_end select_end end")
    # Rebase the raw Count values once. Only the post-router arm takes
    # a fifth timestamp. The other arms return select_end as end.
    norm, scores, select, wall = ((stamp[key] - stamp["start"]) % 2**32
                                  for key in ("norm_end", "scores_end", "select_end", "end"))
    if (stamp["id"] != i or not 0 < norm < scores < select <= wall < 2**31
            or (wall > select) != (arm == "p")
            or previous is not None and not 0 < (stamp["start"] - previous) % 2**32 < 2**31):
        raise ValueError(f"wrong V6E endpoint order at {i}")
    if (case["norm"], case["scores"], case["select"], case["prob"], case["wall"]) != (
            norm, scores-norm, select-scores, wall-select, wall):
        raise ValueError(f"V6E stages disagree with raw Count at {i}")
    check = read(rows, "CHECK", "id rank norm_bad score_bad rank_bad prob_bad ok")
    ranks = "/".join(map(str, RANKS[fixture][:k]))
    if check != dict(id=i, rank=ranks, norm_bad=0, score_bad=0, rank_bad=0, prob_bad=0, ok=1):
        raise ValueError(f"V6E normalization, score, order or probability failure at {i}")
    return dict(case, stamp=stamp, check=check)


def verify(lines):
    rows = deque(lines)
    boot = read(rows, "BOOT", "build memory schema cases")
    plan = read(rows, "PLAN", "arms rows cols be_bytes early_k post_k")
    cal = read(rows, "CAL", "min max")
    if boot != BOOT or plan != PLAN or not 0 < cal["min"] <= cal["max"] < 2**31:
        raise ValueError("wrong V6E boot, plan or calibration")
    cases = []
    for fixture in RANKS:
        for arm in plan["arms"]:
            previous = cases[-1]["stamp"]["end"] if cases else None
            cases.append(sample(rows, len(cases), fixture, arm, previous))
    if list(rows) != [END]:
        raise ValueError("incomplete or extra V6E records")
    return dict(boot=boot, plan=plan, cal=cal, cases=cases, terminal=END,
                timing_usable=False, units="Count")


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.66
