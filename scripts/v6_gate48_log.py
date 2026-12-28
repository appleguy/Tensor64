"""Decode the GATE4 row-48 checkpoint and its two contiguous PI acknowledgements."""
from collections import deque
from functools import partial

from q8_pipe_log import check_profile
from sc64_crossing_log import image_profile
from sc64_trace import MASK
from v6_value_rsp_log import read as parse


BOOT = dict(build="v6g4828", memory=8388608, schema=1, cases=12)
PLAN = dict(arms="usccsusuccus", rows=64, cols=768, tiles=24, cut=48, prefix=17408,
            suffix=11008, cart_prefix=0x1009bc00, cart_suffix=0x100a0000, dram=0x00600040,
            ack_start=170496)
END = "V6G48,END,mode=image_c,cases=12,errors=0,restored=1"
FALLBACK = END.replace("image_c", "fallback")
PROFILE = "id mode boot data restored fast_on fast_end fast_off window ok"
CASE = "id arm warm hit total"
STAMP = "id start work_start seam probe_lo probe_hi resume work_end end"
PI = ("id prefix_issue prefix_len prefix_wr prefix_idle prefix_join suffix_issue suffix_len "
      "suffix_wr suffix_idle suffix_join probe terminal ack_mid ack_end")
CHECK = "id raw_bad logit_bad guard_bad dmem_bad input_bad pi_bad ok"
read = partial(parse, prefix="V6G48")


def timing(c, s, p, window):
    """Unwrap active stamps only. A zero clock can be a real observed Count."""
    split, probe = c["arm"] != "u", c["arm"] == "c"
    hit = probe and not (p["probe"] & 3)
    if ((p["terminal"] | p["probe"]) & 4 or c["hit"] != int(hit)
            or not probe and (p["probe"] or s["probe_lo"] or s["probe_hi"])
            or not split and (s["seam"] or s["resume"])):
        raise ValueError(f"invalid V6G48 status, hit or inactive stamp at {c['id']}")

    # On a hit the prefix is retired at the seam. On a miss there is no
    # mid-consumer spin and the suffix stays on the serial post-work path.
    switch = ("prefix_idle", "prefix_join", "suffix_issue", "suffix_len")
    order = ["start", "prefix_issue", "prefix_len", "work_start"]
    if split:
        order.append("seam")
        if probe:
            order.extend(("probe_lo", "probe_hi"))
        if hit:
            order.extend(switch)
        order.append("resume")
    order.append("work_end")
    if not hit:
        order.extend(switch)
    order.extend(("suffix_idle", "suffix_join", "end"))
    raw = {**s, **p}
    t = {k:(raw[k]-s["start"]) & MASK for k in order}
    if (not t["end"] == c["total"] < window < 2**31
            or any(t[a] >= t[b] for a,b in zip(order, order[1:]))):
        raise ValueError(f"invalid V6G48 stamp order, total or profile at {c['id']}")

    work = t["work_end"]-t["work_start"]
    seam = t["resume"]-t["seam"] if split else 0
    before_resume = "suffix_len" if hit else "probe_hi" if probe else "seam"
    # *_idle is after software sees clear. *_join follows PI IRQ clear and
    # the contiguous ACK store. Neither stamp is the last transferred byte.
    return dict(
        issue=t["work_start"], work=work, body=work-seam, seam=seam, tail=t["end"]-t["work_end"],
        prefix_issue=t["prefix_len"]-t["prefix_issue"], cold_entry=t["work_start"]-t["prefix_len"],
        first_work=t["seam"]-t["work_start"] if split else None,
        last_work=t["work_end"]-t["resume"] if split else None,
        pre_probe=t["probe_lo"]-t["seam"] if probe else 0,
        probe=t["probe_hi"]-t["probe_lo"] if probe else 0,
        resume_gap=t["resume"]-t[before_resume] if split else 0,
        prefix_wait=t["prefix_idle"]-t["probe_hi" if hit else "work_end"],
        prefix_join=t["prefix_join"]-t["prefix_idle"],
        prefix_to_suffix=t["suffix_issue"]-t["prefix_join"],
        suffix_issue=t["suffix_len"]-t["suffix_issue"],
        suffix_wait=t["suffix_idle"]-t["work_end" if hit else "suffix_len"],
        suffix_join=t["suffix_join"]-t["suffix_idle"], release=t["end"]-t["suffix_join"],
        terminal_part="suffix" if hit else "prefix", terminal_busy=bool(p["terminal"] & 3))


def sample(i, image, profile, c, s, p, check, previous):
    check_profile(dict(profile, **{"pass":profile["id"]}), image, i)
    if ((c["id"], s["id"], p["id"], c["arm"], c["warm"]) != (i, i, i, PLAN["arms"][i], int(i >= 3))
            or previous is not None and not 0 < ((s["start"]-previous) & MASK) < 2**31):
        raise ValueError(f"wrong V6G48 arm, order or warm flag at {i}")
    ack = PLAN["ack_start"]+PLAN["prefix"]
    if (p["prefix_wr"]+1, p["suffix_wr"]+1, p["ack_mid"], p["ack_end"]) != (
            PLAN["prefix"], PLAN["suffix"], ack, ack+PLAN["suffix"]):
        raise ValueError(f"wrong V6G48 PI lengths or cumulative ACK at {i}")
    if check != dict(id=i, raw_bad=0, logit_bad=0, guard_bad=0, dmem_bad=0, input_bad=0, pi_bad=0, ok=1):
        raise ValueError(f"V6G48 arithmetic, memory or PI failure at {i}")
    return dict(c, stamp=s, pi=p, check=check, **timing(c, s, p, profile["window"]))


def verify(lines):
    rows = deque(lines)
    image, mode, supported = image_profile(rows, "V6G48")
    boot = read(rows, "BOOT", " ".join(BOOT))
    plan = read(rows, "PLAN", " ".join(PLAN))
    prep = read(rows, "PREP", "repack_act imem")
    if boot != BOOT or plan != PLAN or not all(0 < n < 2**31 for n in prep.values()):
        raise ValueError("wrong V6G48 boot, plan or preparation")
    profiles, cases = [], []
    for i in range(boot["cases"]):
        profile = read(rows, "PROFILE", PROFILE)
        c = read(rows, "CASE", CASE)
        s = read(rows, "STAMP", STAMP)
        p = read(rows, "PI", PI)
        check = read(rows, "CHECK", CHECK)
        previous = cases[-1]["stamp"]["end"] if cases else None
        cases.append(sample(i, image, profile, c, s, p, check, previous))
        profiles.append(profile)
    terminal = END if supported else FALLBACK
    if list(rows) != [terminal]:
        raise ValueError("incomplete or extra V6G48 records")
    return dict(image=image, mode=mode, boot=boot, plan=plan, prep=prep, profiles=profiles, cases=cases,
                warmup_ids=[0, 1, 2], measured_ids=list(range(3, len(cases))), terminal=terminal,
                timing_usable=supported, units="Count")


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.200
