"""V6V cold-cache 64×768 Q8_0 value projections and simultaneous PI."""
from collections import deque

from q8_pipe_log import check_profile
from sc64_crossing_log import image_profile
from sc64_trace import fields, uint
from v6_consumer_pi_log import check_pi


END = "V6V,END,mode=image_c,cases=16,errors=0,restored=1"
FALLBACK = END.replace("image_c", "fallback")
ORDER = ("ci", "ti", "ta", "ca", "ca", "ta", "ti", "ci")
PLAN = dict(arms="/".join(ORDER), repeats=2, rows=64, cols=768, bytes=64*24*34,
            cart=0x10081000, dram=0x00600040, cache="cold")
STRINGS = {"mode", "build", "arms", "cache", "impl", "arm"}


def read(rows, tag, keys):
    parts = rows.popleft().split(",") if rows else []
    data = fields(parts[2:])
    if parts[:2] != ["V6V", tag] or data.keys() != set(keys.split()):
        raise ValueError(f"missing or invalid V6V {tag}")
    return {k: v if k in STRINGS else uint(v, 32) for k, v in data.items()}


def sample(rows, i, impl, arm):
    c = read(rows, "CASE", "id impl arm first bytes issue work tail total")
    identity = dict(id=i, impl=impl, arm=arm, first=int(i == 0), bytes=PLAN["bytes"] if arm == "a" else 0)
    if not identity.items() <= c.items():
        raise ValueError(f"wrong V6V implementation, order or PI size at {i}")
    s = read(rows, "STAMP", "id start work_start work_end end")
    begin, done, end = ((s[k]-s["start"]) % 2**32 for k in ("work_start", "work_end", "end"))
    if s["id"] != i or not 0 < begin < done < end < 2**31:
        raise ValueError(f"wrong V6V stamp order at {i}")
    if (c["issue"], c["work"], c["tail"], c["total"]) != (begin, done-begin, end-done, end):
        raise ValueError(f"V6V interval disagrees with raw stamps at {i}")
    pi = read(rows, "PI", "id len len_end first last final busy busy_lo idle_hi")
    check_pi(c, pi, end, len_end="len_end")
    if not pi["last"] & 3 and pi["last"] != pi["final"]:
        raise ValueError(f"wrong V6V terminal status at {i}")
    check = read(rows, "CHECK", "id logits logit_bad guard_bad input_bad pi_bad ok")
    if check != dict(id=i, logits=PLAN["rows"], logit_bad=0, guard_bad=0, input_bad=0, pi_bad=0, ok=1):
        raise ValueError(f"V6V oracle, guards or data failed at {i}")
    return dict(c, stamp=s, pi=pi, check=check)


def verify(lines):
    rows = deque(lines)
    image, mode, supported = image_profile(rows, "V6V")
    boot = read(rows, "BOOT", "build memory schema cases")
    order = ORDER * PLAN["repeats"]
    if boot != dict(build="v6val27", memory=8388608, schema=1, cases=len(order)):
        raise ValueError("wrong V6V build or case count")
    plan = read(rows, "PLAN", "arms repeats rows cols bytes cart dram cache")
    if plan != PLAN:
        raise ValueError("wrong V6V plan")
    profiles, cases = [], []
    for i, (impl, arm) in enumerate(order):
        p = read(rows, "PROFILE", "id mode boot data restored fast_on fast_end fast_off window ok")
        check_profile(dict(p, **{"pass": i}), image, i)
        c = sample(rows, i, impl, arm)
        if p["id"] != i or not c["total"] < p["window"] < 2**31:
            raise ValueError(f"wrong V6V profile or timing window at {i}")
        profiles.append(p)
        cases.append(c)
    terminal = END if supported else FALLBACK
    if list(rows) != [terminal]:
        raise ValueError("incomplete or extra V6V results")
    return dict(boot=boot, mode=mode, image=image, plan=plan, profiles=profiles,
                cases=cases, terminal=terminal, timing_usable=supported, units="Count")


# Author · paired_capture · Codex GPT-6 · 01a2bb5d-14c9-7f92-932d-752994d74ae0 · trial-dlq.12.45.24.45
