"""Verify a single nonblocking high-to-low PI checkpoint in a signed Q6 sweep."""
from collections import deque
from functools import partial

from q8_pipe_log import check_profile
from sc64_crossing_log import image_profile
from sc64_trace import MASK
from v6_value_rsp_log import read as parse


BOOT = dict(build="v6splitcp1", memory=8388608, schema=1, cases=12)
PLAN = dict(arms="scsccscsscuu", rows=64, cols=512, tiles=16, cut=32, high=14336, low=12544,
            cart_high=0x100a0000, cart_low=0x1009cf00, dram=0x00600040)
END = "V6CP,END,mode=image_c,cases=12,errors=0,restored=1"
FALLBACK = END.replace("image_c", "fallback")
ACK = PLAN["cart_low"] - 0x10000000
STAMP = "id start work_start seam probe_lo probe_hi resume work_end end"
PI = "id high_issue high_len high_wr high_join low_issue low_len low_wr low_join probe terminal ack_mid ack_end"
read = partial(parse, prefix="V6CP")


def timing(c, s, p, window):
    i, split, checkpoint = c["id"], c["arm"] != "u", c["arm"] == "c"
    # A pending IRQ is not DMA_BUSY or IO_BUSY. Only c reads status here.
    if ((p["probe"] | p["terminal"]) & 4
            or not checkpoint and (s["probe_lo"] or s["probe_hi"] or p["probe"])
            or not split and (s["seam"] or s["resume"])):
        raise ValueError(f"wrong V6CP PI status or inactive stamp at {i}")
    hit = checkpoint and not (p["probe"] & 3)
    if c["hit"] != int(hit):
        raise ValueError(f"wrong V6CP checkpoint decision at {i}")

    # A clear checkpoint retires high and posts low at the seam. A busy
    # checkpoint falls through without waiting or issuing anything there.
    switch = ("high_join", "low_issue", "low_len")
    order = ["start", "high_issue", "high_len", "work_start"]
    if split:
        order.append("seam")
        if checkpoint:
            order.extend(("probe_lo", "probe_hi"))
        if hit:
            order.extend(switch)
        order.append("resume")
    order.append("work_end")
    if not hit:
        order.extend(switch)
    order.extend(("low_join", "end"))
    raw = {**s, **p}
    t = {k: (raw[k]-s["start"]) & MASK for k in order}
    if (not t["end"] == c["total"] < window < 2**31
            or any(t[a] >= t[b] for a, b in zip(order, order[1:]))):
        raise ValueError(f"wrong V6CP stamp order, total or profile at {i}")

    # Each join includes host observation and interrupt acknowledgement.
    # The two uncut sweeps have no measured half durations.
    before_high_join = "probe_hi" if hit else "work_end"
    before_resume = "low_len" if hit else "probe_hi" if checkpoint else "seam"
    return dict(
        issue=t["work_start"], work=t["work_end"]-t["work_start"], tail=t["end"]-t["work_end"],
        high_issue=t["high_len"]-t["high_issue"], low_issue=t["low_len"]-t["low_issue"],
        high_join=t["high_join"]-t[before_high_join], high_to_low=t["low_issue"]-t["high_join"],
        low_join=t["low_join"]-t["work_end" if hit else "low_len"], release=t["end"]-t["low_join"],
        first_half=t["seam"]-t["work_start"] if split else None,
        second_half=t["work_end"]-t["resume"] if split else None,
        seam=t["resume"]-t["seam"] if split else 0,
        pre_probe=t["probe_lo"]-t["seam"] if checkpoint else 0,
        probe=t["probe_hi"]-t["probe_lo"] if checkpoint else 0,
        resume_gap=t["resume"]-t[before_resume] if split else 0,
        terminal_part="low" if hit else "high", terminal_busy=bool(p["terminal"] & 3))


def sample(rows, i, arm, window, previous):
    c = read(rows, "CASE", "id arm warm hit total")
    s = read(rows, "STAMP", STAMP)
    p = read(rows, "PI", PI)
    if ((c["id"], s["id"], p["id"], c["arm"], c["warm"]) != (i, i, i, arm, int(i >= 2))
            or previous is not None and not 0 < ((s["start"]-previous) & MASK) < 2**31):
        raise ValueError(f"wrong V6CP arm, order or warm flag at {i}")
    # High lands above the hole. It cannot advance a contiguous byte ACK.
    if (p["high_wr"]+1, p["low_wr"]+1, p["ack_mid"], p["ack_end"]) != (
            PLAN["high"], PLAN["low"], ACK, ACK+PLAN["low"]+PLAN["high"]):
        raise ValueError(f"wrong V6CP PI lengths or contiguous ACK at {i}")
    counts = timing(c, s, p, window)
    check = read(rows, "CHECK", "id raw_bad logit_bad guard_bad dmem_bad input_bad pi_bad ok")
    if check != dict(id=i, raw_bad=0, logit_bad=0, guard_bad=0, dmem_bad=0, input_bad=0, pi_bad=0, ok=1):
        raise ValueError(f"V6CP arithmetic, memory or PI failure at {i}")
    return dict(c, stamp=s, pi=p, check=check, **counts)


def verify(lines):
    rows = deque(lines)
    image, mode, supported = image_profile(rows, "V6CP")
    boot = read(rows, "BOOT", " ".join(BOOT))
    plan = read(rows, "PLAN", " ".join(PLAN))
    prep = read(rows, "PREP", "repack_act imem")
    if boot != BOOT or plan != PLAN or not all(0 < n < 2**31 for n in prep.values()):
        raise ValueError("wrong V6CP boot, plan or preparation")
    profiles, cases = [], []
    for i, arm in enumerate(plan["arms"]):
        p = read(rows, "PROFILE", "id mode boot data restored fast_on fast_end fast_off window ok")
        check_profile(dict(p, **{"pass": p["id"]}), image, i)
        previous = cases[-1]["stamp"]["end"] if cases else None
        cases.append(sample(rows, i, arm, p["window"], previous))
        profiles.append(p)
    terminal = END if supported else FALLBACK
    if list(rows) != [terminal]:
        raise ValueError("incomplete or extra V6CP records")
    return dict(image=image, mode=mode, boot=boot, plan=plan, prep=prep, profiles=profiles, cases=cases,
                warmup_ids=[0, 1], measured_ids=list(range(2, len(cases))), terminal=terminal,
                timing_usable=supported, units="Count")


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.143
