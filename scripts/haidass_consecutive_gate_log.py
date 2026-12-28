"""Verify the HCG 24-row consecutive gate sweep and its paired PI/SP polls."""
from collections import deque

from haidass_gate_sweep_log import AFTER, CUTS, NEIGHBOR
from haidass_row_pair_log import POINTS, profile, read, timed_command
from sc64_crossing_log import image_profile


END = "HCG,END,mode=image_c,cases=14,errors=0,restored=1"
FALLBACK = END.replace("image_c", "fallback")
PLAN = dict(arms="cdcddccddccddc", rows=24, k=512, outputs=3328, slabs=15, pi_reads=29,
            bytes=1287936, pitch=26880, act=19712, sums=20736, out=6400)
BASES = (7488240, 4287024, 4422192, 4557360, 4692528, 4827696)


def serial_read(rows, case, piece):
    r = read(rows, "READ", "id piece wall0 len0 len1 pi_prev pi1 first idle", "HCG")
    a, b, prev, end = [(r[k]-r["wall0"]) % 2**32 for k in ("len0", "len1", "pi_prev", "pi1")]
    if ((r["id"], r["piece"]) != (case, piece) or not 0 < a < b <= prev < end < 2**31
            or r["first"] & 5 != 1 or r["idle"] & 7):
        raise ValueError(f"wrong HCG serial PI at {case}/{piece}")
    return dict(r, pi=end, pi_poll_width=end-prev)


def command(rows, case, slab, i, imem, origin, lower, upper):
    r = read(rows, "CMD", "id slab i imem " + POINTS + " before after", "HCG")
    if r["slab"] != slab or (r["setup0"]-origin) % 2**32 <= lower:
        raise ValueError(f"wrong or overlapping HCG command at {case}/{slab}/{i}")
    return timed_command(r, case, i, imem, origin, upper, "HCG")


def piece_at(slab, i, step):
    # The last down read follows the first four-row M command in either arm.
    if slab == 14:
        return 28 if i == 1 else None
    if 1 <= slab <= 13 and i == step:
        return NEIGHBOR[slab]
    if slab < 13 and i == 2*step:
        return AFTER.get(slab)
    return None


def observation(r, cmd, piece, lower, at):
    wall0, a, b, prev, done = [at(r[k]) for k in ("wall0", "len0", "len1", "pi_prev", "pi1")]
    setup0, setup1, sp0, issued, sp_prev, sp1, end = [at(cmd[k]) for k in POINTS.split()]
    if (any(r[k] != cmd[k] for k in ("id", "slab", "i")) or r["piece"] != piece
            or not lower < wall0 < a < b < setup0 or r["first"] & 5 != 1 or r["idle"] & 7):
        raise ValueError(f"wrong HCG joint PI at {cmd['id']}/{piece}")
    if r["at_sp"] & 7 == 0:
        # The setup itself can hide a short transfer. Only the two bounds
        # were observed; sp0 is an upper limit on the completion time.
        valid = (prev, done) == (b, sp0)
    else:
        # After the initial setup poll, each paired poll shares one stamp.
        # Unlike SP, PI was already known busy before the SP command issued.
        valid = (r["at_sp"] & 5 == 1 and issued < done < end
                 and (prev == setup1 or issued < prev < done)
                 and (done >= sp1 or sp_prev >= done)
                 and (done <= sp1 or prev >= sp1)
                 and (done != sp1 or prev == (setup1 if sp_prev == issued else sp_prev)))
    if not valid:
        raise ValueError(f"impossible HCG paired poll at {cmd['id']}/{piece}")
    return dict(r, pi=done-wall0, pi_poll_width=done-prev, tail=max(0, done-sp1))


def sample(rows, case, arm, window, previous):
    c = read(rows, "CASE", "id arm warmup full0 start wide1 full1 reformat wide charged full", "HCG")
    origin = c["full0"]

    def at(t):
        return (t-origin) % 2**32

    start, wide1, end = [at(c[k]) for k in ("start", "wide1", "full1")]
    if ((c["id"], c["arm"], c["warmup"]) != (case, arm, int(case < 2))
            or previous is not None and not 0 < (origin-previous) % 2**32 < 2**31
            or not 0 < start < wide1 < end < window < 2**31
            or (c["wide"], c["charged"], c["full"]) != (wide1-start, end-start, end)):
        raise ValueError(f"wrong HCG case or charge at {case}")
    reads = [serial_read(rows, case, piece) for piece in range(10)]
    cursor = -1
    for r in reads:
        if not cursor < at(r["wall0"]) < at(r["pi1"]) < start:
            raise ValueError(f"overlapping HCG ingress at {case}/{r['piece']}")
        cursor = at(r["pi1"])
    packs, prep, pi, cmds = [], [], [], []
    for slab in range(15):
        step = 2 if arm == "d" and slab < 14 else 1
        imem = 1856 if slab == 14 else 2320 if step == 2 else 1816
        for i in range(0, 6, step):
            if slab == 0:
                p = read(rows, "PACK", "id i pack0 pack1", "HCG")
                a, b = at(p["pack0"]), at(p["pack1"])
                if (p["id"], p["i"]) != (case, i) or not cursor < a < b < wide1:
                    raise ValueError(f"wrong HCG packing at {case}/{i}")
                packs.append(dict(p, reformat=b-a))
                if arm == "d":
                    prep.append(command(rows, case, 15, i, 840, origin, a, b-1))
                cursor = b
            piece = piece_at(slab, i, step)
            if piece is not None:
                r = read(rows, "PI", "id slab i piece wall0 len0 len1 pi_prev pi1 first at_sp idle", "HCG")
            cmd = command(rows, case, slab, i, imem, origin, cursor, end)
            if piece is not None:
                pi.append(observation(r, cmd, piece, cursor, at))
            cmds.append(cmd)
            cursor = at(cmd["end"])
        if slab == 13 and cursor != wide1:
            raise ValueError(f"wrong HCG wide endpoint at {case}")
    if (origin != reads[0]["wall0"] or c["start"] != packs[0]["pack0"] or cursor != end
            or c["reformat"] != sum(p["reformat"] for p in packs)
            or [r["piece"] for r in reads+pi] != list(range(len(CUTS)))):
        raise ValueError(f"wrong HCG endpoints, packing or transfer order at {case}")
    check = read(rows, "CHECK", "id words out_bad carrier_bad panel_bad guard_bad act_bad dmem_bad imem_bad ok", "HCG")
    if check != dict(id=case, words=79872, out_bad=0, carrier_bad=0, panel_bad=0, guard_bad=0,
                     act_bad=0, dmem_bad=0, imem_bad=0, ok=1):
        raise ValueError(f"failed HCG output, packet or guard check at {case}")
    return dict(c, reads=reads, packs=packs, prep=prep, pi=pi, cmds=cmds, check=check)


def verify(lines):
    rows = deque(lines)
    image, mode, supported = image_profile(rows, "HCG")
    boot = read(rows, "BOOT", "build memory schema cases", "HCG")
    plan = read(rows, "PLAN", " ".join(PLAN), "HCG")
    if boot != dict(build="hcg28r1", memory=8388608, schema=1, cases=14) or plan != PLAN:
        raise ValueError("wrong HCG build, shape or order")
    groups, cuts = [], []
    for i, base in enumerate(BASES):
        r = read(rows, "ROW", "i base panel paired", "HCG")
        if tuple(r.values()) != (i, base, 4981872+((i-1) % 6)*13312, 4981872+(i//2)*8448):
            raise ValueError(f"wrong HCG row layout at {i}")
        groups.append(r)
    for piece, cut in enumerate(CUTS):
        r = read(rows, "CUT", "piece original cart dest bytes", "HCG")
        if tuple(r.values()) != (piece, *cut):
            raise ValueError(f"wrong HCG cut at {piece}")
        cuts.append(r)
    profiles, cases = [], []
    for i, arm in enumerate(plan["arms"]):
        p = profile(rows, "HCG", image, i)
        cases.append(sample(rows, i, arm, p["window"], cases[-1]["full1"] if cases else None))
        profiles.append(p)
    terminal = END if supported else FALLBACK
    if list(rows) != [terminal]:
        raise ValueError("incomplete or extra HCG records")
    return dict(image=image, mode=mode, boot=boot, plan=plan, rows=groups, cuts=cuts,
                profiles=profiles, cases=cases, warmup_ids=[0, 1], measured_ids=list(range(2, len(cases))),
                terminal=terminal, timing_usable=supported, units="Count")


# Author · paired_capture · Codex GPT-6 · 01a2bb5d-14c9-7f92-932d-752994d74ae0 · trial-dlq.12.45.24.172
