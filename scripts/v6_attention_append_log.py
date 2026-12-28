"""Verify paired V6KA and V6KT append and reader intervals for the two KV blocks."""
from collections import deque
from functools import partial

from sc64_crossing_log import read as parse
from sc64_trace import MASK


BOOT = dict(build="v6ka28", schema=1, ctx=128, heads=12, kv=4, dim=64, count_hz=46875000, cases=117)
LIVE = (4, 8, 16, 32, 64, 65, 96, 127, 128)
DIAG = (64, 65, 128)
PLAN = dict(lives="/".join(map(str, LIVE)), main="hffhfhhf", unroll="huuh", diag="/".join(map(str, DIAG)))
END = "V6KA,END,cases=117,errors=0"
TILES_BOOT = dict(BOOT, build="v6kt28")
TILES_PLAN = dict(lives=PLAN["lives"], reader="fttftfft", bridge="iffi", diag=PLAN["diag"])
TILES_END = "V6KT,END,cases=117,errors=0"
TIME = ("live mode rep arm append_start append_end start end append wall "
        "qk soft av groups kv_bad out_bad")
read = partial(parse, prefix="V6KA")


def sample(rows, live, mode, rep, arm, *, prefix="V6KA"):
    t = read(rows, "TIME", TIME, prefix=prefix)
    if (t["live"], t["mode"], t["rep"], t["arm"], t["kv_bad"], t["out_bad"]) != (
            live, mode, rep, arm, 0, 0):
        raise ValueError(f"wrong {prefix} order or arithmetic at {live}/{mode}/{rep}")
    # Keep both measured intervals. Include the intervening host gap only
    # in total. Calibration rows do not imply a timer correction.
    a, start, end = [(t[k]-t["append_start"]) & MASK for k in ("append_end", "start", "end")]
    if not 0 < a <= start < end < 2**31 or (t["append"], t["wall"]) != (a, end-start):
        raise ValueError(f"{prefix} append or reader Count mismatch at {live}/{mode}/{rep}")
    stages = (t["qk"], t["soft"], t["av"])
    if mode == "diag":
        if t["groups"] != BOOT["kv"] or not all(stages) or sum(stages) > t["wall"]:
            raise ValueError(f"inconsistent {prefix} diagnostic at {live}/{rep}")
    elif any(stages) or t["groups"]:
        raise ValueError(f"unexpected {prefix} stamps at {live}/{mode}/{rep}")
    return dict(t, gap=start-a, total=end)


def _sweep(lines, prefix, boot, plan, diagnostic, terminal):
    rows = deque(lines)
    for tag, expected in (("BOOT", boot), ("PLAN", plan)):
        if not rows or rows.popleft() != f"{prefix},{tag}," + ",".join(f"{k}={v}" for k, v in expected.items()):
            raise ValueError(f"wrong {prefix} {tag}")
    # The two ordered comparison modes appear between lives and diag in PLAN.
    comparisons = [(k, v) for k, v in plan.items() if k not in ("lives", "diag")]
    brackets, cases = [], []
    for live in LIVE:
        cal = read(rows, "CAL", "live pre_min pre_max post_min post_max", prefix=prefix)
        if cal["live"] != live or cal["pre_min"] > cal["pre_max"] or cal["post_min"] > cal["post_max"]:
            raise ValueError(f"wrong {prefix} calibration at {live}")
        brackets.append(cal)
        for mode, order in (*comparisons, ("diag", diagnostic if live in DIAG else "")):
            cases.extend(sample(rows, live, mode, rep, arm, prefix=prefix) for rep, arm in enumerate(order))
    if len(cases) != boot["cases"] or list(rows) != [terminal]:
        raise ValueError(f"incomplete or extra {prefix} results")
    # Only a physical runner receipt can enable timing for this guest.
    return dict(boot=boot, plan=plan, brackets=brackets, cases=cases, terminal=terminal,
                timing_usable=False, units="Count")


def verify(lines):
    return _sweep(lines, "V6KA", BOOT, PLAN, "hfu", END)


def verify_tiles(lines):
    # i and f share the scalar reader. f and t share the split K/V append.
    return _sweep(lines, "V6KT", TILES_BOOT, TILES_PLAN, "ift", TILES_END)


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.117, .126
