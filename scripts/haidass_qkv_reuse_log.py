"""Verify HQR two-read ingress, one panel charge and seven ordered QKV slabs."""
from collections import deque

from haidass_acc_active_log import PANEL_IMEM, PANEL_REQUESTS, STAMPS, check_io, command_counts
from q8_pipe_log import check_profile
from sc64_crossing_log import image_profile
from v6_value_rsp_log import read


END = "HQR,END,mode=image_c,cases=14,errors=0,restored=1"
FALLBACK = END.replace("image_c", "fallback")
PLAN = dict(arms="CDCDDCCDDCCDDC", rows=4, k=512, outputs=1536, slabs=7, pi_reads=8,
            bytes=396288, act=4306736, sums=4307760, out=4293424, pitch=26880,
            panel=4981872, base=6962928)
# ROM addresses, including the low-page aliases of model cuts 0, 1, 5 and 6.
# Slab 2 straddles a 128 KiB boundary and therefore takes two sequential reads.
CUTS = ((0, 0x10100000, 57792), (1, 0x1010e1c0, 57792), (2, 0x10576c00, 37888),
        (2, 0x10580000, 19904), (3, 0x10584dc0, 57792), (4, 0x10120000, 57792),
        (5, 0x1012e1c0, 57792), (6, 0x10592f80, 49536))


def ingress(rows, i, piece):
    r = read(rows, "READ", "id piece wall0 len0 len1 pi_prev pi1 first idle", "HQR")
    a, b, prev, end = [(r[k]-r["wall0"]) % 2**32 for k in ("len0", "len1", "pi_prev", "pi1")]
    if ((r["id"], r["piece"]) != (i, piece) or not 0 < a < b <= prev < end < 2**31
            or r["first"] & 5 != 1 or r["idle"] & 7):
        raise ValueError(f"wrong HQR ingress read at {i}/{piece}")
    return dict(r, pi=end)


def command(rows, i, arm, slab, window, previous):
    stamp = read(rows, "STAMP", "id slab " + STAMPS, "HQR")
    io = read(rows, "IO", "id slab imem requests piece wr_len first at_sp idle before after", "HQR")
    # The final 192-output M command has neither a new PI transfer nor a panel.
    piece = slab+2
    active = int(piece < len(CUTS))
    imem, requests = (PANEL_IMEM[arm.lower()], PANEL_REQUESTS[arm.lower()]) if active else (1856, 358)
    if (stamp["slab"], io["slab"], io["piece"], io["imem"], io["requests"]) != (
            slab, slab, piece, imem, requests):
        raise ValueError(f"wrong HQR slab or linked command at {i}/{slab}")
    check_io(io, i, active, CUTS[piece][2] if active else 0, "HQR")
    spans = command_counts(i, active, stamp, window, previous, "HQR")
    return dict(slab=slab, active=active, piece=piece, imem=imem, requests=requests,
                stamp=stamp, io=io, **spans)


def sample(rows, i, arm, window, previous):
    c = read(rows, "CASE", "id arm warmup full0 pack0 pack1 full1 reformat charged wall full", "HQR")
    if ((c["id"], c["arm"], c["warmup"]) != (i, arm, int(i < 2))
            or not 0 < c["full"] < window < 2**31
            or previous is not None and not 0 < (c["full0"]-previous) % 2**32 < 2**31):
        raise ValueError(f"wrong HQR case, order or profile at {i}")

    def at(t):
        return (t-c["full0"]) % 2**32

    reads = [ingress(rows, i, j) for j in range(2)]
    pack0, pack1 = at(c["pack0"]), at(c["pack1"])
    if (reads[0]["wall0"] != c["full0"]
            or not reads[0]["pi"] < at(reads[1]["wall0"]) < at(reads[1]["pi1"]) < pack0 <= pack1 < c["full"]
            or bool(pack1-pack0) != (arm == "D")):
        raise ValueError(f"wrong HQR initial reads or one-time pack at {i}")
    slabs = []
    prior = c["pack1"]
    for j in range(PLAN["slabs"]):
        slab = command(rows, i, arm, j, window, prior)
        stamp = slab["stamp"]
        if not at(prior) < at(stamp["wall0"]) < at(stamp["wall1"]) <= c["full"]:
            raise ValueError(f"wrong HQR inter-slab order at {i}/{j}")
        prior = stamp["wall1"]
        slabs.append(slab)
    full = at(prior)
    wall0 = at(slabs[0]["stamp"]["wall0"])
    if (c["full1"], c["reformat"], c["charged"], c["wall"], c["full"]) != (
            prior, pack1-pack0, full-pack0, full-wall0, full):
        raise ValueError(f"HQR Count spans disagree at {i}")
    check = read(rows, "CHECK", "id words out_bad carrier_bad panel_bad guard_bad act_bad dmem_bad imem_bad ok", "HQR")
    if check != dict(id=i, words=6144, out_bad=0, carrier_bad=0, panel_bad=0, guard_bad=0,
                     act_bad=0, dmem_bad=0, imem_bad=0, ok=1):
        raise ValueError(f"HQR output, carrier, panel, guard or SP failure at {i}")
    return dict(c, ingress=pack0, reads=reads, slabs=slabs, check=check)


def verify(lines):
    rows = deque(lines)
    image, mode, supported = image_profile(rows, "HQR")
    boot = read(rows, "BOOT", "build memory schema cases", "HQR")
    if boot != dict(build="hqr28r1", memory=8388608, schema=1, cases=len(PLAN["arms"])):
        raise ValueError("wrong HQR build or case count")
    plan = read(rows, "PLAN", " ".join(PLAN), "HQR")
    if plan != PLAN:
        raise ValueError("wrong HQR plan")
    cuts, dest = [], plan["base"]
    for piece, (slab, cart, size) in enumerate(CUTS):
        cut = read(rows, "CUT", "piece slab cart dest bytes", "HQR")
        if cut != dict(piece=piece, slab=slab, cart=cart, dest=dest, bytes=size):
            raise ValueError(f"wrong HQR PI cut at {piece}")
        dest += size
        cuts.append(cut)
    profiles, cases = [], []
    for i, arm in enumerate(plan["arms"]):
        p = read(rows, "PROFILE", "id mode boot data restored fast_on fast_end fast_off window ok", "HQR")
        check_profile(dict(p, **{"pass": p["id"]}), image, i)
        cases.append(sample(rows, i, arm, p["window"], cases[-1]["full1"] if cases else None))
        profiles.append(p)
    terminal = END if supported else FALLBACK
    if list(rows) != [terminal]:
        raise ValueError("missing or extra HQR results")
    return dict(boot=boot, image=image, mode=mode, plan=plan, cuts=cuts, profiles=profiles, cases=cases,
                warmup_ids=[0, 1], measured_ids=list(range(2, len(cases))), terminal=terminal,
                timing_usable=supported, units="Count")


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.102
