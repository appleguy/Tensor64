"""Verify V6KA matching append and reader intervals for the two KV blocks."""
from collections import deque
from functools import partial

from sc64_crossing_log import read as parse
from sc64_trace import MASK


BOOT = dict(build="v6ka28", schema=1, ctx=128, heads=12, kv=4, dim=64, count_hz=46875000, cases=117)
LIVE = (4, 8, 16, 32, 64, 65, 96, 127, 128)
DIAG = (64, 65, 128)
PLAN = dict(lives="/".join(map(str, LIVE)), main="hffhfhhf", unroll="huuh", diag="/".join(map(str, DIAG)))
END = "V6KA,END,cases=117,errors=0"
TIME = ("live mode rep arm append_start append_end start end append wall "
        "qk soft av groups kv_bad out_bad")
read = partial(parse, prefix="V6KA")


def sample(rows, live, mode, rep, arm):
    t = read(rows, "TIME", TIME)
    if (t["live"], t["mode"], t["rep"], t["arm"], t["kv_bad"], t["out_bad"]) != (
            live, mode, rep, arm, 0, 0):
        raise ValueError(f"wrong V6KA order or arithmetic at {live}/{mode}/{rep}")
    # Keep both measured intervals. Include the intervening host gap only
    # in total. Calibration rows do not imply a timer correction.
    a, start, end = [(t[k]-t["append_start"]) & MASK for k in ("append_end", "start", "end")]
    if not 0 < a <= start < end < 2**31 or (t["append"], t["wall"]) != (a, end-start):
        raise ValueError(f"V6KA append or reader Count mismatch at {live}/{mode}/{rep}")
    stages = (t["qk"], t["soft"], t["av"])
    if mode == "diag":
        if t["groups"] != BOOT["kv"] or not all(stages) or sum(stages) > t["wall"]:
            raise ValueError(f"inconsistent V6KA diagnostic at {live}/{rep}")
    elif any(stages) or t["groups"]:
        raise ValueError(f"unexpected V6KA stamps at {live}/{mode}/{rep}")
    return dict(t, gap=start-a, total=end)


def verify(lines):
    rows = deque(lines)
    for tag, expected in (("BOOT", BOOT), ("PLAN", PLAN)):
        if not rows or rows.popleft() != f"V6KA,{tag}," + ",".join(f"{k}={v}" for k, v in expected.items()):
            raise ValueError(f"wrong V6KA {tag}")
    brackets, cases = [], []
    for live in LIVE:
        cal = read(rows, "CAL", "live pre_min pre_max post_min post_max")
        if cal["live"] != live or cal["pre_min"] > cal["pre_max"] or cal["post_min"] > cal["post_max"]:
            raise ValueError(f"wrong V6KA calibration at {live}")
        brackets.append(cal)
        for mode, order in (("main", PLAN["main"]), ("unroll", PLAN["unroll"]),
                            ("diag", "hfu" if live in DIAG else "")):
            cases.extend(sample(rows, live, mode, rep, arm) for rep, arm in enumerate(order))
    if len(cases) != BOOT["cases"] or list(rows) != [END]:
        raise ValueError("incomplete or extra V6KA results")
    # Only a physical runner receipt can enable timing for this guest.
    return dict(boot=BOOT, plan=PLAN, brackets=brackets, cases=cases, terminal=END,
                timing_usable=False, units="Count")


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.117
