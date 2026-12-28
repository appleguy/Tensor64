"""HAP command, HPR placement and HPN panel receipts with PI-idle/active SP runs."""
from collections import deque

from q8_pipe_log import check_profile
from sc64_crossing_log import image_profile
from v6_value_rsp_log import read


END = "HAP,END,mode=image_c,cases=20,errors=0,restored=1"
FALLBACK = END.replace("image_c", "fallback")
ROW_END = END.replace("HAP", "HPR")
ROW_FALLBACK = ROW_END.replace("image_c", "fallback")
PANEL_END = "HPN,END,mode=image_c,cases=40,errors=0,restored=1"
PANEL_FALLBACK = PANEL_END.replace("image_c", "fallback")
PLAN = dict(arms="aAbBaABbAbaBbBAaBabA", rows=4, outputs=224, k=512, cart=0x1010e1c0,
            dram=6962928, next=7020720, act=7507952, sums=7508976, out=7494640, pitch=26880,
            bytes=57792, sp_bytes=90176, requests=417)
IMEM = {"a": 1616, "b": 1856}
ROW_PLAN = dict(arms=PLAN["arms"], rows=4, outputs=224, k=512, cart=0x10576c00,
                dram=6962928, next=7078512, act=7507952, sums=7508976, out=7494640,
                alt_act=4306736, alt_sums=4307760, alt_out=4293424, pitch=26880,
                bytes=57792, pi_bytes=37888, sp_bytes=90176, requests=417)
PANEL_PLAN = dict(arms="aAbBcCdDabdcABDCBCADbcadcdbaCDBADACBdacb", rows=4, outputs=224, k=512,
                  cart=0x10576c00, dram=6962928, next=7078512, act=4306736, sums=4307760,
                  out=4293424, pitch=26880, panel=4981872, bytes=57792, pi_bytes=37888, sp_bytes=90176)
PANEL_REQUESTS = dict(a=417, b=249, c=368, d=200)
PANEL_IMEM = dict(a=1856, b=1840, c=1840, d=1816)
STAMPS = "wall0 len0 len1 setup0 setup1 sp0 issued pi_prev pi1 sp_prev sp1 wall1"


def command_counts(i, active, stamp, window, previous, prefix):
    """Derive durations from one command's ordered PI and SP observations."""
    t = [(stamp[k] - stamp["wall0"]) % 2**32 for k in STAMPS.split()]
    _, _, length, setup0, setup1, sp0, issued, pi_prev, pi1, sp_prev, sp1, end = t
    if (stamp["id"] != i or not all(x < y for x, y in zip(t[:6], t[1:7]))
            or not issued <= sp_prev < sp1 < end < window < 2**31
            or previous is not None and not 0 < (stamp["wall0"] - previous) % 2**32 < 2**31):
        raise ValueError(f"wrong {prefix} endpoint order or profile at {i}")
    if active:
        # Each poll reads PI and SP status, then stamps both together. A
        # later completion must still have been busy at the earlier one.
        if (not issued <= pi_prev < pi1 < end
                or (pi1 == sp1 and pi_prev != sp_prev)
                or (pi1 < sp1 and sp_prev < pi1)
                or (sp1 < pi1 and pi_prev < sp1)):
            raise ValueError(f"impossible {prefix} paired observations at {i}")
    elif not pi_prev == pi1 == length:
        raise ValueError(f"unexpected {prefix} PI observation on idle arm at {i}")
    return dict(setup=setup1-setup0, pi=pi1 if active else 0, submit=issued-sp0,
                wait=sp1-issued, total=sp1-sp0, tail=max(pi1-sp1, 0), wall=end)


def check_counts(case, stamp, window, previous, prefix="HAP"):
    expected = command_counts(case["id"], case["active"], stamp, window, previous, prefix)
    if not expected.items() <= case.items():
        raise ValueError(f"{prefix} durations disagree with raw Count at {case['id']}")


def check_io(io, i, active, pi_bytes, prefix):
    # Active requires PI DMA_BUSY and no error, regardless of IO_BUSY.
    # On an idle arm the guest leaves the idle field equal to first.
    mask = 5 if active else 7
    if (io["id"] != i or io["wr_len"] != (pi_bytes-1 if active else 0)
            or any(io[k] & mask != active for k in ("first", "at_sp")) or io["idle"] & 7
            or (not active and io["idle"] != io["first"])
            or io["before"] & 0xd != 1 or io["after"] & 0xf != 3):
        raise ValueError(f"{prefix} PI or SP status failure at {i}")


def check_polls(poll, case, stamp, prefix="HPR"):
    """A single PI transfer and SP launch share polls through the last completion."""
    i, active = case["id"], case["active"]
    p, s = poll["pi_busy"], poll["sp_live"]
    dma, both = poll["dma_busy"], poll["pi_dma"]
    # With no reissue, each busy interval is a prefix of the samples.
    # DMA_BUSY and DMA_FULL each imply a live SP. The final poll sees
    # neither engine running. None of these counters is elapsed time.
    if (poll["id"] != i or poll["samples"] != max(p, s)+1 or poll["pi_sp"] != min(p, s)
            or poll["dma_full"] > s or dma > s or both > min(p, dma)
            or dma-both > s-poll["pi_sp"] or (not active and p)):
        raise ValueError(f"inconsistent {prefix} joint poll counters at {i}")
    if (s == 0) != (stamp["sp_prev"] == stamp["issued"]):
        raise ValueError(f"{prefix} first SP observation disagrees with live samples at {i}")
    # The last live stamp is the issued stamp if no busy poll occurred.
    # Completions one poll apart share a last-busy / first-done stamp.
    if active and ((p == 0) != (stamp["pi_prev"] == stamp["issued"])
                   or (p > s) != (case["tail"] > 0)
                   or (p == s) != (stamp["pi1"] == stamp["sp1"])
                   or (p == s+1) != (stamp["pi_prev"] == stamp["sp1"])
                   or (s == p+1) != (stamp["sp_prev"] == stamp["pi1"])):
        raise ValueError(f"{prefix} joint polls disagree with Count observations at {i}")


def check_pack(pack, case, stamp, window, previous):
    """Charge the whole interval from panel preparation through the final poll."""
    i, arm = case["id"], case["arm"]
    packed, wide = int(arm in "bd"), int(arm in "cd")
    if (pack["id"], pack["packed"], pack["wide"], pack["bytes"], pack["bad"]) != (
            i, packed, wide, packed*4096, 0):
        raise ValueError(f"wrong HPN panel mode, size or verification at {i}")
    # The gap from pack1 to wall0 is included even in the unpacked control.
    start = pack["pack0"]
    reformat = (pack["pack1"] - start) % 2**32
    before_wall = (stamp["wall0"] - start) % 2**32
    charged = (stamp["wall1"] - start) % 2**32
    if (previous is not None and not 0 < (start - previous) % 2**32 < 2**31
            or not reformat < before_wall < charged < window
            or bool(reformat) != bool(packed)
            or (pack["reformat"], pack["charged"]) != (reformat, charged)):
        raise ValueError(f"HPN preparation and charged Count mismatch at {i}")


def sample(rows, i, code, window, previous, prefix="HAP", warmups=4):
    panel = prefix == "HPN"
    keys = "id arm active warmup imem" + (" requests" if panel else "") + " setup pi submit wait total tail wall"
    case = read(rows, "CASE", keys, prefix)
    arm, active = code.lower(), int(code.isupper())
    if panel:
        imem = PANEL_IMEM[arm]
        pi_bytes = PANEL_PLAN["pi_bytes"]
        if case["requests"] != PANEL_REQUESTS[arm]:
            raise ValueError(f"wrong HPN SP request count at {i}")
    else:
        # HAP varies the kernel, HPR varies placement while using the same kernel.
        imem = IMEM["b"] if prefix == "HPR" else IMEM[arm]
        pi_bytes = ROW_PLAN["pi_bytes"] if prefix == "HPR" else PLAN["bytes"]
    if (case["id"], case["arm"], case["active"], case["warmup"], case["imem"]) != (
            i, arm, active, int(i < warmups), imem):
        raise ValueError(f"wrong {prefix} command or warmup at {i}")
    stamp = read(rows, "STAMP", "id " + STAMPS, prefix)
    check_counts(case, stamp, window, previous, prefix)
    io = read(rows, "IO", "id wr_len first at_sp idle before after", prefix)
    check_io(io, i, active, pi_bytes, prefix)
    if prefix in ("HPR", "HPN"):
        poll = read(rows, "POLL", "id samples pi_busy sp_live dma_busy dma_full pi_sp pi_dma", prefix)
        check_polls(poll, case, stamp, prefix)
        case["poll"] = poll
    if panel:
        pack = read(rows, "PACK", "id packed wide bytes pack0 pack1 reformat charged bad", prefix)
        check_pack(pack, case, stamp, window, previous)
        case["pack"] = pack
    check = read(rows, "CHECK", "id words out_bad carrier_bad pi_bad guard_bad act_bad dmem_bad imem_bad ok", prefix)
    if check != dict(id=i, words=896, out_bad=0, carrier_bad=0, pi_bad=0, guard_bad=0,
                     act_bad=0, dmem_bad=0, imem_bad=0, ok=1):
        raise ValueError(f"{prefix} output, carrier, PI, guard, activation or SP memory failure at {i}")
    return dict(case, stamp=stamp, io=io, check=check)


def verify(lines, *, prefix_row=False):
    if prefix_row:
        return _verify(lines, "HPR", "hpr28r1", ROW_PLAN, ROW_END, ROW_FALLBACK, 4)
    return _verify(lines, "HAP", "hap28r1", PLAN, END, FALLBACK, 4)


def verify_panel(lines):
    return _verify(lines, "HPN", "hpn28r1", PANEL_PLAN, PANEL_END, PANEL_FALLBACK, 8)


def _verify(lines, prefix, build, expected, end, fallback, warmups):
    rows = deque(lines)
    image, mode, supported = image_profile(rows, prefix)
    boot = read(rows, "BOOT", "build memory schema cases", prefix)
    if boot != dict(build=build, memory=8388608, schema=1, cases=len(expected["arms"])):
        raise ValueError(f"wrong {prefix} build or case count")
    plan = read(rows, "PLAN", " ".join(expected), prefix)
    if plan != expected:
        raise ValueError(f"wrong {prefix} plan")
    cases, profiles = [], []
    for i, code in enumerate(plan["arms"]):
        profile = read(rows, "PROFILE", "id mode boot data restored fast_on fast_end fast_off window ok", prefix)
        check_profile(dict(profile, **{"pass": profile["id"]}), image, i)
        previous = cases[-1]["stamp"]["wall1"] if cases else None
        cases.append(sample(rows, i, code, profile["window"], previous, prefix, warmups))
        profiles.append(profile)
    terminal = end if supported else fallback
    if list(rows) != [terminal]:
        raise ValueError(f"incomplete or extra {prefix} records")
    return dict(boot=boot, mode=mode, image=image, plan=plan, profiles=profiles, cases=cases,
                warmup_ids=list(range(warmups)), measured_ids=list(range(warmups, len(cases))), terminal=terminal,
                timing_usable=supported, units="Count")


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.75
# HPR · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.89
# HPN · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.92
