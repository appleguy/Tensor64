"""Decode HGS first-use sweeps with interleaved serial and joint PI reads."""
from collections import deque

from haidass_row_pair_log import POINTS, pi_observation, profile, read, timed_command
from sc64_crossing_log import image_profile


END = "HGS,END,mode=image_c,cases=14,errors=0,restored=1"
FALLBACK = END.replace("image_c", "fallback")
PLAN = dict(arms="cdcddccddccddc", rows=8, k=512, outputs=3328, slabs=15, pi_reads=29,
            bytes=1287936, row0=4422192, row1=4557360, pitch=26880, act=19712, sums=20736,
            out=6400, panel0=4995184, panel1=5008496, paired=4990320)
# Guest sweep.h in PI issue order. Both sources are offsets, without cart base.
# original, proxy ROM, ring destination, bytes
CUTS = (
    (58589184, 655360, 6979440, 57792), (58646976, 713152, 7037232, 57792),
    (6026496, 783616, 7095024, 2816), (6029312, 786432, 7097840, 54976),
    (6084288, 841408, 7152816, 57792), (58327040, 917504, 7210608, 57792),
    (58384832, 975296, 7268400, 57792), (6142080, 1161344, 7326192, 18304),
    (6160384, 1179648, 7344496, 39488), (6199872, 1219136, 7383984, 57792),
    (6257664, 1276928, 6962928, 33792), (6291456, 1310720, 6996720, 24000),
    (6315456, 1334720, 7020720, 57792), (58458112, 1441792, 7078512, 57792),
    (58515904, 1499584, 7136304, 57792), (6373248, 1654656, 7194096, 49280),
    (6422528, 1703936, 7243376, 8512), (6431040, 1712448, 7251888, 57792),
    (58589184, 1835008, 7309680, 49536), (58638720, 1884544, 7359216, 53664),
    (6488832, 2032384, 7412880, 53664), (6542496, 2086048, 6962928, 11104),
    (6553600, 2097152, 6974032, 42560), (6596160, 2139712, 7016592, 53664),
    (6649824, 2193376, 7070256, 34848), (6684672, 2228224, 7105104, 18816),
    (58327040, 2359296, 7123920, 53664), (58380704, 2412960, 7177584, 53664),
    (6703488, 2509184, 7231248, 53664),
)
SERIAL = (*range(10), 11, 16, 20, 22, 25, 28)
NEIGHBOR = (29, 10, 12, 13, 14, 15, 17, 18, 19, 21, 23, 24, 26, 27, 29)
AFTER = {1: 11, 5: 16, 8: 20, 9: 22, 11: 25, 13: 28}


def serial_read(rows, i, piece):
    r = read(rows, "READ", "id piece wall0 len0 len1 pi_prev pi1 first idle", "HGS")
    a, b, prev, end = [(r[k]-r["wall0"]) % 2**32 for k in ("len0", "len1", "pi_prev", "pi1")]
    if ((r["id"], r["piece"]) != (i, piece) or not 0 < a < b <= prev < end < 2**31
            or r["first"] & 5 != 1 or r["idle"] & 7):
        raise ValueError(f"wrong HGS serial PI at {i}/{piece}")
    return dict(r, pi=end, pi_poll_width=end-prev)


def command(rows, i, n, j, imem, origin, lower, upper):
    r = read(rows, "CMD", "id slab i imem " + POINTS + " before after", "HGS")
    if r["slab"] != n or (r["setup0"]-origin) % 2**32 <= lower:
        raise ValueError(f"wrong or overlapping HGS command at {i}/{n}/{j}")
    return timed_command(r, i, j, imem, origin, upper-1, "HGS")


def slab(rows, i, arm, n, piece):
    s = read(rows, "SLAB", "id slab piece wall0 len0 len1 pi_prev pi1 wall1 first at_sp idle", "HGS")
    active = int(piece != len(CUTS))
    mask = 5 if active else 7
    if ((s["id"], s["slab"], s["piece"]) != (i, n, piece) or s["idle"] & 7
            or any(s[k] & mask != active for k in ("first", "at_sp"))):
        raise ValueError(f"wrong HGS slab or PI status at {i}/{n}")

    def at(t):
        return (t-s["wall0"]) % 2**32

    wall = at(s["wall1"])
    if not 0 < at(s["len0"]) < at(s["len1"]) < wall < 2**31:
        raise ValueError(f"wrong HGS slab interval at {i}/{n}")
    # Both arms run two original four-row M commands on the 192-output tail.
    images = (1856, 1856) if n == 14 else (1816, 1816) if arm == "c" else (2320,)
    cmds = []
    prior = s["len1"]
    for j, imem in enumerate(images):
        cmd = command(rows, i, n, j, imem, s["wall0"], at(prior), wall)
        cmds.append(cmd)
        prior = cmd["end"]
    s["active"] = active
    pi, width = pi_observation(s, cmds, at)
    stop = at(cmds[-1]["sp1"])
    return dict(s, cmds=cmds, pi=pi, pi_poll_width=width, wall=wall,
                work=stop-at(cmds[0]["setup0"]), tail=max(0, pi-stop))


def sample(rows, i, arm, window, previous):
    c = read(rows, "CASE", "id arm warmup full0 pack0 pack1 full1 reformat charged wall full", "HGS")
    if ((c["id"], c["arm"], c["warmup"]) != (i, arm, int(i < 2))
            or previous is not None and not 0 < (c["full0"]-previous) % 2**32 < 2**31):
        raise ValueError(f"wrong HGS case at {i}")
    reads = [serial_read(rows, i, piece) for piece in SERIAL]

    def at(t):
        return (t-c["full0"]) % 2**32

    a, b, end = (at(c[k]) for k in ("pack0", "pack1", "full1"))
    if (not 0 < a < b < end < window < 2**31 or c["full"] != end
            or c["reformat"] != b-a or c["charged"] != end-a):
        raise ValueError(f"wrong HGS full or panel charge at {i}")
    prep = command(rows, i, 15, 0, 840, c["full0"], a, b) if arm == "d" else None
    slabs = [slab(rows, i, arm, n, piece) for n, piece in enumerate(NEIGHBOR)]
    if (c["full0"] != reads[0]["wall0"] or c["full1"] != slabs[-1]["wall1"]
            or c["wall"] != end-at(slabs[0]["wall0"])):
        raise ValueError(f"wrong HGS sweep endpoints at {i}")
    # The guest prints the serial reads together. Reconstruct actual issue
    # order to reject a reused ring slot or a serial read inside a joint poll.
    serial = {r["piece"]: (r["wall0"], r["pi1"]) for r in reads}
    spans = [serial[p] for p in range(10)] + [(c["pack0"], c["pack1"])]
    for n, s in enumerate(slabs):
        spans.append((s["wall0"], s["wall1"]))
        if n in AFTER:
            spans.append(serial[AFTER[n]])
    points = [at(t) for interval in spans for t in interval]
    if any(left >= right for left, right in zip(points, points[1:])):
        raise ValueError(f"wrong HGS PI or packing order at {i}")
    check = read(rows, "CHECK", "id words out_bad carrier_bad panel_bad guard_bad act_bad dmem_bad imem_bad ok", "HGS")
    if check != dict(id=i, words=26624, out_bad=0, carrier_bad=0, panel_bad=0, guard_bad=0,
                     act_bad=0, dmem_bad=0, imem_bad=0, ok=1):
        raise ValueError(f"failed HGS output, packet or guard check at {i}")
    return dict(c, reads=reads, prep=prep, slabs=slabs, check=check)


def verify(lines):
    rows = deque(lines)
    image, mode, supported = image_profile(rows, "HGS")
    boot = read(rows, "BOOT", "build memory schema cases", "HGS")
    plan = read(rows, "PLAN", " ".join(PLAN), "HGS")
    if boot != dict(build="hgs28r1", memory=8388608, schema=1, cases=14) or plan != PLAN:
        raise ValueError("wrong HGS build, shape or order")
    cuts = []
    for piece, cut in enumerate(CUTS):
        r = read(rows, "CUT", "piece original cart dest bytes", "HGS")
        if tuple(r.values()) != (piece, *cut):
            raise ValueError(f"wrong HGS cut at {piece}")
        cuts.append(r)
    profiles, cases = [], []
    for i, arm in enumerate(plan["arms"]):
        p = profile(rows, "HGS", image, i)
        cases.append(sample(rows, i, arm, p["window"], cases[-1]["full1"] if cases else None))
        profiles.append(p)
    terminal = END if supported else FALLBACK
    if list(rows) != [terminal]:
        raise ValueError("incomplete or extra HGS records")
    return dict(image=image, mode=mode, boot=boot, plan=plan, cuts=cuts, profiles=profiles,
                cases=cases, warmup_ids=[0, 1], measured_ids=list(range(2, len(cases))),
                terminal=terminal, timing_usable=supported, units="Count")


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.151
