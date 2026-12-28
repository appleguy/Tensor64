"""Verify V6R (A8) and V6A (A12) RSP value fixtures with active and idle PI."""
from collections import deque

from q8_pipe_log import check_profile
from sc64_crossing_log import image_profile
from sc64_trace import fields, uint
from v6_consumer_pi_log import check_pi


END = "V6R,END,mode=image_c,cases=16,errors=0,restored=1"
FALLBACK = END.replace("image_c", "fallback")
A12_END = END.replace("V6R", "V6A")
A12_FALLBACK = A12_END.replace("image_c", "fallback")
FIXTURES = ("regular", "edge")
ORDER = "iaaiaiia"
PLAN = dict(arms=ORDER, rows=64, cols=768, groups=24, strips=3,
            bytes=52224, cart=0x10081000, dram=0x00600040)
STRINGS = {"mode", "build", "arms", "fixture", "arm"}


def read(rows, tag, keys, prefix):
    parts = rows.popleft().split(",") if rows else []
    values = fields(parts[2:])
    if parts[:2] != [prefix, tag] or list(values) != keys.split():
        raise ValueError(f"missing or invalid {prefix} {tag}")
    return {k: v if k in STRINGS else uint(v, 32) for k, v in values.items()}


def sample(rows, i, fixture, arm, prefix):
    case = read(rows, "CASE", "id fixture arm first bytes issue work tail total", prefix)
    size = PLAN["bytes"] if arm == "a" else 0
    if (case["id"], case["fixture"], case["arm"], case["first"], case["bytes"]) != (
            i, fixture, arm, int(i % len(ORDER) == 0), size):
        raise ValueError(f"wrong V6R fixture, arm or PI size at {i}")
    stamp = read(rows, "STAMP", "id start work_start work_end end", prefix)
    start, stop, end = ((stamp[k] - stamp["start"]) % 2**32 for k in ("work_start", "work_end", "end"))
    if stamp["id"] != i or not 0 < start < stop < end < 2**31:
        raise ValueError(f"wrong V6R stamp order at {i}")
    if (case["issue"], case["work"], case["tail"], case["total"]) != (start, stop-start, end-stop, end):
        raise ValueError(f"V6R interval disagrees with raw Count at {i}")
    pi = read(rows, "PI", "id wr_len len len_end first last final busy busy_lo idle_hi", prefix)
    check_pi(case, pi, end, len_end="len_end")
    if pi["wr_len"] != (size-1 if size else 0) or (not pi["last"] & 3 and pi["last"] != pi["final"]):
        raise ValueError(f"wrong V6R PI length or drain at {i}")
    check = read(rows, "CHECK", "id dots logits dot_bad logit_bad guard_bad input_bad pi_bad ok", prefix)
    if check != dict(id=i, dots=1536, logits=64, dot_bad=0, logit_bad=0,
                     guard_bad=0, input_bad=0, pi_bad=0, ok=1):
        raise ValueError(f"V6R dots, logits, guards or payload failed at {i}")
    return dict(case, stamp=stamp, pi=pi, check=check)


def verify(lines, *, a12=False):
    rows = deque(lines)
    prefix, build = ("V6A","v6a12val") if a12 else ("V6R","v6vrsp28")
    image, mode, supported = image_profile(rows, prefix)
    boot = read(rows, "BOOT", "build memory schema cases", prefix)
    if boot != dict(build=build, memory=8388608, schema=1, cases=16):
        raise ValueError("wrong V6R build or case count")
    plan = read(rows, "PLAN", "arms rows cols groups strips bytes cart dram", prefix)
    if plan != PLAN:
        raise ValueError("wrong V6R plan")
    prep, profiles, cases = {}, [], []
    for fixture in FIXTURES:
        p = read(rows, "PREP", "fixture act setup code_bytes", prefix)
        if (p["fixture"] != fixture or p["code_bytes"] != 352
                or not all(0 < p[k] < 2**31 for k in ("act", "setup"))):
            raise ValueError("wrong V6R activation or IMEM preparation")
        prep[fixture] = p
        for arm in ORDER:
            i = len(cases)
            profile = read(rows, "PROFILE", "id mode boot data restored fast_on fast_end fast_off window ok", prefix)
            check_profile(dict(profile, **{"pass": i}), image, i)
            case = sample(rows, i, fixture, arm, prefix)
            if profile["id"] != i or not case["total"] < profile["window"] < 2**31:
                raise ValueError(f"wrong V6R profile or timing window at {i}")
            profiles.append(profile)
            cases.append(case)
    terminals = (A12_END,A12_FALLBACK) if a12 else (END,FALLBACK)
    terminal = terminals[0 if supported else 1]
    if list(rows) != [terminal]:
        raise ValueError("incomplete or extra V6R results")
    return dict(boot=boot, mode=mode, image=image, plan=plan, prep=prep, profiles=profiles,
                cases=cases, terminal=terminal, timing_usable=supported, units="Count")


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.47
