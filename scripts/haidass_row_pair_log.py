"""Validate the HRP first-use and HRA prepacked paired-row arms."""
from collections import deque

from q8_pipe_log import check_profile
from sc64_crossing_log import image_profile
from sc64_trace import fields, uint


END = "HRP,END,mode=image_c,cases=14,errors=0,restored=1"
FALLBACK = END.replace("image_c", "fallback")
PLAN = dict(arms="cdcddccddccddc", rows=8, outputs=224, k=512, dram=6979440, bytes=57792,
            row0=4422192, row1=4557360, act=19712, sums=20736, out=6400, pitch=26880,
            panel0=4995184, panel1=5008496, paired=4990320)
IMEM = {("c", "r"): 1816, ("d", "p"): 840, ("d", "r"): 2320}
POINTS = "setup0 setup1 sp0 issued sp_prev sp1 end"
ACTIVE_END = "HRA,END,mode=image_c,cases=56,errors=0,restored=1"
ACTIVE_FALLBACK = ACTIVE_END.replace("image_c", "fallback")
ACTIVE_PLAN = dict(arms="cdCDcdCDDCdccdCDDCdccdCDDCdc", rows=8, outputs=224, k=512, bytes=57792,
                   row0=4422192, row1=4557360, act=19712, sums=20736, pitch=26880,
                   panel0=4995184, panel1=5008496, paired=4990320)
MAPS = (dict(site=0, slab=8, dram=6962928, out=13568, original=58638720,
             cart=573824, dest=7359216, pi_bytes=53664),
        dict(site=1, slab=2, dram=7095024, out=8192, original=6315456,
             cart=679360, dest=7020720, pi_bytes=57792))


def read(rows, tag, keys, prefix="HRP"):
    parts = rows.popleft().split(",") if rows else []
    data = fields(parts[2:])
    if parts[:2] != [prefix, tag] or list(data) != keys.split():
        raise ValueError(f"missing or malformed {prefix} {tag}")
    strings = ("build", "mode", "arms", "arm", "kind")
    return {k: v if k in strings else uint(v, 32) for k, v in data.items()}


def timed_command(r, i, index, imem, origin, limit, prefix):
    if (r["id"], r["i"], r["imem"]) != (i, index, imem):
        raise ValueError(f"wrong {prefix} command or IMEM at {i}/{index}")
    if r["before"] & 0xd != 1 or r["after"] & 0xf != 3:
        raise ValueError(f"wrong {prefix} SP halt at {i}/{index}")
    # A common origin makes cross-command order checkable over Count wrap.
    t = [(r[k]-origin) % 2**32 for k in POINTS.split()]
    setup0, setup1, sp0, issued, prev, sp1, end = t
    if not setup0 < setup1 < sp0 < issued <= prev < sp1 < end <= limit:
        raise ValueError(f"wrong {prefix} Count order at {i}/{index}")
    # prev is issued when no live poll was observed. poll_width is an
    # observation interval, already contained in the inclusive wait.
    return dict(r, setup=setup1-setup0, submit=issued-sp0, wait=sp1-issued, total=sp1-sp0,
                poll_width=sp1-prev, wall=end-setup0)


def command(rows, case, index, kind):
    r = read(rows, "CMD", "id i kind imem " + POINTS + " before after pi0 pi1")
    if r["kind"] != kind or (r["pi0"] | r["pi1"]) & 7:
        raise ValueError(f"wrong HRP kind or PI status at {case['id']}/{index}")
    return timed_command(r, case["id"], index, IMEM[case["arm"], kind], case["pack0"], case["charged"], "HRP")


def profile(rows, prefix, image, i):
    p = read(rows, "PROFILE", "id mode boot data restored fast_on fast_end fast_off window ok", prefix)
    check_profile(dict(p, **{"pass": p["id"]}), image, i)
    return p


def sample(rows, i, arm, window, previous):
    c = read(rows, "CASE", "id arm warmup pack0 pack1 first last commands charged wall")
    kinds = "rr" if arm == "c" else "pr"
    if (c["id"], c["arm"], c["warmup"], c["commands"]) != (i, arm, int(i < 2), kinds.count("r")):
        raise ValueError(f"wrong HRP arm, warmup or run count at {i}")

    def at(t):
        return (t-c["pack0"]) % 2**32

    packed, first, last = at(c["pack1"]), at(c["first"]), at(c["last"])
    if (not 0 < packed <= first < last < window < 2**31
            or (c["charged"], c["wall"]) != (last, last-first)
            or previous is not None and not 0 < (c["pack0"]-previous) % 2**32 < 2**31):
        raise ValueError(f"wrong HRP charged interval or profile at {i}")
    cmds = [command(rows, c, j, k) for j, k in enumerate(kinds)]
    one, two = cmds
    # The run-only wall excludes packing. On d the first SP command is
    # packing and is already paid for in the outer charged interval.
    if (c["first"] != cmds[kinds.index("r")]["setup0"] or c["last"] != two["end"]
            or at(one["end"]) >= at(two["setup0"])
            or arm == "d" and at(one["end"]) > packed):
        raise ValueError(f"HRP packing or run boundaries disagree at {i}")
    check = read(rows, "CHECK", "id words carrier_bad panel_bad act_bad out_bad guard_bad imem_bad ok")
    if check != dict(id=i, words=1792, carrier_bad=0, panel_bad=0, act_bad=0, out_bad=0,
                     guard_bad=0, imem_bad=0, ok=1):
        raise ValueError(f"HRP carrier, packing, arithmetic or guard failed at {i}")
    return dict(c, cmds=cmds, reformat=packed, prelaunch=first-packed, check=check)


def verify(lines):
    rows = deque(lines)
    image, mode, supported = image_profile(rows, "HRP")
    boot = read(rows, "BOOT", "build memory schema cases")
    if boot != dict(build="hrp28r1", memory=8388608, schema=1, cases=len(PLAN["arms"])):
        raise ValueError("wrong HRP build or count")
    plan = read(rows, "PLAN", " ".join(PLAN))
    if plan != PLAN:
        raise ValueError("wrong HRP shape, order or allocation")
    profiles, cases = [], []
    for i, arm in enumerate(plan["arms"]):
        p = profile(rows, "HRP", image, i)
        cases.append(sample(rows, i, arm, p["window"], cases[-1]["last"] if cases else None))
        profiles.append(p)
    terminal = END if supported else FALLBACK
    if list(rows) != [terminal]:
        raise ValueError("incomplete or extra HRP records")
    return dict(image=image, mode=mode, boot=boot, plan=plan, profiles=profiles, cases=cases,
                warmup_ids=[0, 1], measured_ids=list(range(2, len(cases))), terminal=terminal,
                timing_usable=supported, units="Count")


def pi_observation(c, cmds, at):
    """Check a single PI read whose paired polls can span two SP commands."""
    prev, done = at(c["pi_prev"]), at(c["pi1"])
    if not c["active"]:
        if prev != done or done != at(c["len1"]):
            raise ValueError("unexpected HRA idle PI observation")
        return 0, 0
    # Command zero on c returns immediately after its SP completion. A
    # pending PI read carries the last busy poll across the next setup.
    second = len(cmds) == 2 and done > at(cmds[0]["sp1"])
    cmd = cmds[int(second)]
    issued, sp_prev, sp1, end = [at(cmd[k]) for k in ("issued", "sp_prev", "sp1", "end")]
    initial = at(cmds[0]["sp1"]) if second else issued
    if (not issued < done < end or not (prev == initial or issued < prev < done)
            or done < sp1 and sp_prev < done
            or done > sp1 and prev < sp1
            or done == sp1 and prev != (initial if sp_prev == issued else sp_prev)):
        raise ValueError(f"impossible HRA paired poll at {c['id']}")
    return done, done-prev


def active_sample(rows, i, site, arm, warmup, window, previous):
    c = read(rows, "CASE", "id site arm warmup active commands wall0 len0 len1 pi_prev pi1 wall1 wall work tail", "HRA")
    active = int(arm.isupper())
    count = 2 if arm.lower() == "c" else 1
    if (c["id"], c["site"], c["arm"], c["warmup"], c["active"], c["commands"]) != (
            i, site, arm, warmup, active, count):
        raise ValueError(f"wrong HRA site, arm or run count at {i}")
    io = read(rows, "IO", "id first at_sp idle wr_len", "HRA")
    mask = 5 if active else 7
    if (io["id"] != i or io["idle"] & 7 or any(io[k] & mask != active for k in ("first", "at_sp"))
            or io["wr_len"] != (MAPS[site]["pi_bytes"]-1 if active else 0)):
        raise ValueError(f"wrong HRA PI status or length at {i}")

    def at(t):
        return (t-c["wall0"]) % 2**32

    wall = at(c["wall1"])
    if (not 0 < at(c["len0"]) < at(c["len1"]) < wall < window < 2**31
            or previous is not None and not 0 < (c["wall0"]-previous) % 2**32 < 2**31):
        raise ValueError(f"wrong HRA case window at {i}")
    cmds = []
    prior = c["len1"]
    for j in range(count):
        r = read(rows, "CMD", "id i imem " + POINTS + " before after", "HRA")
        if at(r["setup0"]) <= at(prior):
            raise ValueError(f"overlapping HRA commands at {i}/{j}")
        cmds.append(timed_command(r, i, j, IMEM[arm.lower(), "r"], c["wall0"], wall-1, "HRA"))
        prior = r["end"]
    pi, width = pi_observation(c, cmds, at)
    stop = at(cmds[-1]["sp1"])
    if (c["wall"], c["work"], c["tail"]) != (wall, stop-at(cmds[0]["setup0"]), max(0, pi-stop)):
        raise ValueError(f"wrong HRA wall, work or exposed PI tail at {i}")
    check = read(rows, "CHECK", "id words carrier_bad panel_bad act_bad out_bad guard_bad imem_bad pi_bad ok", "HRA")
    if check != dict(id=i, words=1792, carrier_bad=0, panel_bad=0, act_bad=0, out_bad=0,
                     guard_bad=0, imem_bad=0, pi_bad=0, ok=1):
        raise ValueError(f"HRA output, guard or PI mismatch at {i}")
    return dict(c, io=io, cmds=cmds, check=check, pi=pi, pi_poll_width=width)


def verify_active(lines):
    rows = deque(lines)
    image, mode, supported = image_profile(rows, "HRA")
    boot = read(rows, "BOOT", "build memory schema cases", "HRA")
    plan = read(rows, "PLAN", " ".join(ACTIVE_PLAN), "HRA")
    maps = [read(rows, "MAP", " ".join(m), "HRA") for m in MAPS]
    if (boot != dict(build="hra28r1", memory=8388608, schema=1, cases=56)
            or plan != ACTIVE_PLAN or tuple(maps) != MAPS):
        raise ValueError("wrong HRA build, order or PI geometry")
    profiles, cases, warmups, measured = [], [], [], []
    for site in range(len(maps)):
        for rep, arm in enumerate(plan["arms"]):
            i = len(cases)
            p = profile(rows, "HRA", image, i)
            previous = cases[-1]["wall1"] if cases else None
            cases.append(active_sample(rows, i, site, arm, int(rep < 4), p["window"], previous))
            profiles.append(p)
            (warmups if rep < 4 else measured).append(i)
    terminal = ACTIVE_END if supported else ACTIVE_FALLBACK
    if list(rows) != [terminal]:
        raise ValueError("incomplete or extra HRA records")
    return dict(image=image, mode=mode, boot=boot, plan=plan, maps=maps, profiles=profiles,
                cases=cases, warmup_ids=warmups, measured_ids=measured, terminal=terminal,
                timing_usable=supported, units="Count")


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.116, .130
