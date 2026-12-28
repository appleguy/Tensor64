"""Cold-cache 64×768 Q8_0 value projections and simultaneous PI."""
from collections import deque

from q8_pipe_log import check_profile
from sc64_crossing_log import image_profile
from sc64_trace import fields, uint
from v6_consumer_pi_log import check_pi


END = "V6V,END,mode=image_c,cases=16,errors=0,restored=1"
FALLBACK = END.replace("image_c", "fallback")
MULTI_END = END.replace("V6V", "V6U")
MULTI_FALLBACK = MULTI_END.replace("image_c", "fallback")
DECODE_END = "V6Z,END,mode=image_c,cases=12,errors=0,restored=1"
DECODE_FALLBACK = DECODE_END.replace("image_c", "fallback")
ORDERED_END = END.replace("V6V", "V6Y")
ORDERED_FALLBACK = ORDERED_END.replace("image_c", "fallback")
BLOCK_END = DECODE_END.replace("V6Z", "V6VB")
BLOCK_FALLBACK = BLOCK_END.replace("image_c", "fallback")
EXACT32_END = DECODE_END.replace("V6Z", "V6X32")
EXACT32_FALLBACK = EXACT32_END.replace("image_c", "fallback")
PROMPT_END = END.replace("V6V", "V6VT")
PROMPT_FALLBACK = PROMPT_END.replace("image_c", "fallback")
PAIR_END = END.replace("V6V", "V6XP")
PAIR_FALLBACK = PAIR_END.replace("image_c", "fallback")
ORDER = ("ci", "ti", "ta", "ca", "ca", "ta", "ti", "ci")
PLAN = dict(arms="/".join(ORDER), repeats=2, rows=64, cols=768, bytes=64*24*34,
            cart=0x10081000, dram=0x00600040, cache="cold")
MULTI_PLAN = dict(PLAN, arms="ti/di/ta/da/da/ta/di/ti/si/mi/sa/ma/ma/sa/mi/si", repeats=1)
DECODE_PLAN = dict(PLAN, arms="ti/ci/hi/ta/ca/ha/ha/ca/ta/hi/ci/ti", repeats=1)
ORDERED_PLAN = dict(PLAN, arms="ti/ci/si/ni/ta/ca/sa/na/na/sa/ca/ta/ni/si/ci/ti", repeats=1)
BLOCK_PLAN = dict(PLAN, arms="ci/pi/bi/ca/pa/ba/ba/pa/ca/bi/pi/ci", repeats=1)
EXACT32_PLAN = dict(PLAN, arms="bi/si/si/bi/ba/sa/sa/ba/bi/si/si/bi", repeats=1)
PROMPT_PLAN = dict(PLAN, arms="ti/bi/mi/si/ta/ba/ma/sa/sa/ma/ba/ta/si/mi/bi/ti", repeats=1)
PAIR_PLAN = dict(PLAN, arms="bi/xi/si/pi/ba/xa/sa/pa/pa/sa/xa/ba/pi/si/xi/bi", repeats=1)
PAIRED = {"V6U": "sm", "V6VT": "sm", "V6XP": "sp"}
STRINGS = {"mode", "build", "arms", "cache", "impl", "arm"}


def read(rows, tag, keys, prefix="V6V"):
    parts = rows.popleft().split(",") if rows else []
    data = fields(parts[2:])
    if parts[:2] != [prefix, tag] or data.keys() != set(keys.split()):
        raise ValueError(f"missing or invalid {prefix} {tag}")
    return {k: v if k in STRINGS else uint(v, 32) for k, v in data.items()}


def sample(rows, i, impl, arm, prefix="V6V", *, read_sp=None):
    setup = read(rows, "SETUP", "id start cache_end profile_end", prefix) if prefix in ("V6VT", "V6XP") else None
    c = read(rows, "CASE", "id impl arm first bytes issue work tail total", prefix)
    identity = dict(id=i, impl=impl, arm=arm, first=int(i == 0), bytes=PLAN["bytes"] if arm == "a" else 0)
    if not identity.items() <= c.items():
        raise ValueError(f"wrong {prefix} implementation, order or PI size at {i}")
    s = read(rows, "STAMP", "id start work_start work_end end", prefix)
    begin, done, end = ((s[k]-s["start"]) % 2**32 for k in ("work_start", "work_end", "end"))
    if s["id"] != i or not 0 < begin < done < end < 2**31:
        raise ValueError(f"wrong {prefix} stamp order at {i}")
    if (c["issue"], c["work"], c["tail"], c["total"]) != (begin, done-begin, end-done, end):
        raise ValueError(f"{prefix} interval disagrees with raw stamps at {i}")
    if setup is not None:
        cache, profile = ((setup[k] - setup["start"]) % 2**32 for k in ("cache_end", "profile_end"))
        started = (s["start"] - setup["start"]) % 2**32
        if setup["id"] != i or not 0 < cache < profile <= started < 2**31:
            raise ValueError(f"{prefix} invalid setup order at {i}")
        c["setup"] = dict(setup, cache=cache, profile=profile-cache, gap=started-profile)
    pi = read(rows, "PI", "id len len_end first last final busy busy_lo idle_hi", prefix)
    check_pi(c, pi, end, len_end="len_end")
    if not pi["last"] & 3 and pi["last"] != pi["final"]:
        raise ValueError(f"wrong {prefix} terminal status at {i}")
    if read_sp is not None:
        c["sp"] = read_sp(rows, c)
    check = read(rows, "CHECK", "id logits logit_bad guard_bad input_bad pi_bad ok", prefix)
    # Implementation letters are local to each guest. V6X32 s is a single vector.
    logits = PLAN["rows"] * (2 if impl in PAIRED.get(prefix, "") else 1)
    if check != dict(id=i, logits=logits, logit_bad=0, guard_bad=0, input_bad=0, pi_bad=0, ok=1):
        raise ValueError(f"{prefix} oracle, guards or data failed at {i}")
    return dict(c, stamp=s, pi=pi, check=check)


def verify(lines, *, multi=False):
    if multi:
        return verify_plan(lines, "V6U", "v6multi28", MULTI_PLAN, MULTI_END, MULTI_FALLBACK)
    return verify_plan(lines, "V6V", "v6val27", PLAN, END, FALLBACK)


def verify_decode(lines):
    return verify_plan(lines, "V6Z", "v6dec28", DECODE_PLAN, DECODE_END, DECODE_FALLBACK)


def verify_ordered(lines):
    return verify_plan(lines, "V6Y", "v6ord28", ORDERED_PLAN, ORDERED_END, ORDERED_FALLBACK)


def verify_block(lines):
    return verify_plan(lines, "V6VB", "v6blk28", BLOCK_PLAN, BLOCK_END, BLOCK_FALLBACK)


def verify_exact32(lines):
    return verify_plan(lines, "V6X32", "v6x3228", EXACT32_PLAN, EXACT32_END, EXACT32_FALLBACK)


def verify_prompt(lines):
    return verify_plan(lines, "V6VT", "v6prm28", PROMPT_PLAN, PROMPT_END, PROMPT_FALLBACK)


def verify_pair(lines):
    return verify_plan(lines, "V6XP", "v6xpr28", PAIR_PLAN, PAIR_END, PAIR_FALLBACK)


def verify_plan(lines, prefix, build, expected, end, fallback, *, read_sp=None):
    rows = deque(lines)
    image, mode, supported = image_profile(rows, prefix)
    boot = read(rows, "BOOT", "build memory schema cases", prefix)
    order = expected["arms"].split("/") * expected["repeats"]
    if boot != dict(build=build, memory=8388608, schema=1, cases=len(order)):
        raise ValueError(f"wrong {prefix} build or case count")
    plan = read(rows, "PLAN", "arms repeats rows cols bytes cart dram cache", prefix)
    if plan != expected:
        raise ValueError(f"wrong {prefix} plan")
    profiles, cases = [], []
    for i, (impl, arm) in enumerate(order):
        p = read(rows, "PROFILE", "id mode boot data restored fast_on fast_end fast_off window ok", prefix)
        check_profile(dict(p, **{"pass": i}), image, i)
        c = sample(rows, i, impl, arm, prefix, read_sp=read_sp)
        if p["id"] != i or not c["total"] < p["window"] < 2**31:
            raise ValueError(f"wrong {prefix} profile or timing window at {i}")
        profiles.append(p)
        cases.append(c)
    terminal = end if supported else fallback
    if list(rows) != [terminal]:
        raise ValueError(f"incomplete or extra {prefix} results")
    return dict(boot=boot, mode=mode, image=image, plan=plan, profiles=profiles,
                cases=cases, terminal=terminal, timing_usable=supported, units="Count")


# Author · paired_capture · Codex GPT-6 · 01a2bb5d-14c9-7f92-932d-752994d74ae0 · trial-dlq.12.45.24.45
# V6U · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.78
# V6Z · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.84
# V6Y · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.86
# V6VP · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.94
# V6X32 · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.216
# V6XP · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.225
