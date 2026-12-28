"""HAC bare-SP command receipts. The PI profile is restored before SP launch."""
from collections import deque

from q8_pipe_log import check_profile
from sc64_crossing_log import image_profile
from v6_value_rsp_log import read


END = "HAC,END,mode=image_c,cases=10,errors=0,restored=1"
FALLBACK = END.replace("image_c", "fallback")
PLAN = dict(arms="ababbabaab", rows=4, outputs=64, k=512, cart=0x105bb480,
            dram=0x006a3ef0, bytes=16512, sp_bytes=25856, requests=122)
IMEM = {"a": 1608, "b": 1848}
STAMPS = "setup0 setup1 pi0 len0 len1 pi1 sp0 issued sp1"


def sample(rows, i, arm, window, previous):
    case = read(rows, "CASE", "id arm warmup imem setup pi submit wait total", "HAC")
    if (case["id"], case["arm"], case["warmup"], case["imem"]) != (i, arm, int(i < 2), IMEM[arm]):
        raise ValueError(f"wrong HAC command or warmup at {i}")
    stamp = read(rows, "STAMP", "id " + STAMPS, "HAC")
    # All raw endpoints are uint32. Rebase before checking exact elapsed
    # Counts so the interval may include a CP0 Count wrap.
    t = [(stamp[k] - stamp["setup0"]) % 2**32 for k in STAMPS.split()]
    if (stamp["id"] != i or not all(x < y for x, y in zip(t, t[1:])) or t[-1] >= 2**31
            or previous is not None and not 0 < (stamp["setup0"] - previous) % 2**32 < 2**31):
        raise ValueError(f"wrong HAC endpoint order at {i}")
    _, setup, pi0, _, _, pi1, sp0, issued, sp1 = t
    if (case["setup"], case["pi"], case["submit"], case["wait"], case["total"]) != (
            setup, pi1-pi0, issued-sp0, sp1-issued, sp1-sp0):
        raise ValueError(f"HAC durations disagree with raw Count at {i}")
    if not case["pi"] < window < sp0-setup:
        raise ValueError(f"HAC PI profile crosses the setup or command boundary at {i}")
    io = read(rows, "IO", "id wr_len first idle before after", "HAC")
    # PI first may already be idle. In that case the guest never polls again.
    if (io["id"] != i or io["wr_len"] != PLAN["bytes"]-1
            or io["first"] & 4 or io["idle"] & 7
            or (not io["first"] & 3 and io["first"] != io["idle"])
            or io["before"] & 0xd != 1 or io["after"] & 0xf != 3):
        raise ValueError(f"HAC transfer, SP halt or BREAK failed at {i}")
    check = read(rows, "CHECK", "id words out_bad pi_bad guard_bad act_bad dmem_bad imem_bad ok", "HAC")
    if check != dict(id=i, words=256, out_bad=0, pi_bad=0, guard_bad=0,
                     act_bad=0, dmem_bad=0, imem_bad=0, ok=1):
        raise ValueError(f"HAC output, PI carrier, guard, activation or SP memory failure at {i}")
    return dict(case, stamp=stamp, io=io, check=check)


def verify(lines):
    rows = deque(lines)
    image, mode, supported = image_profile(rows, "HAC")
    boot = read(rows, "BOOT", "build memory schema cases", "HAC")
    if boot != dict(build="hac28r1", memory=8388608, schema=1, cases=10):
        raise ValueError("wrong HAC build or case count")
    plan = read(rows, "PLAN", "arms rows outputs k cart dram bytes sp_bytes requests", "HAC")
    if plan != PLAN:
        raise ValueError("wrong HAC plan")
    cases, profiles = [], []
    for i, arm in enumerate(plan["arms"]):
        profile = read(rows, "PROFILE", "id mode boot data restored fast_on fast_end fast_off window ok", "HAC")
        check_profile(dict(profile, **{"pass": profile["id"]}), image, i)
        previous = cases[-1]["stamp"]["sp1"] if cases else None
        cases.append(sample(rows, i, arm, profile["window"], previous))
        profiles.append(profile)
    terminal = END if supported else FALLBACK
    if list(rows) != [terminal]:
        raise ValueError("incomplete or extra HAC records")
    return dict(boot=boot, mode=mode, image=image, plan=plan, profiles=profiles, cases=cases,
                warmup_ids=[0, 1], measured_ids=list(range(2, 10)), terminal=terminal,
                timing_usable=supported, units="Count")


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.58
