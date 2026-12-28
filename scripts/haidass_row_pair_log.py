"""Validate the HRP CPU-packed two-command and SP-packed paired-row arms."""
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


def read(rows, tag, keys):
    parts = rows.popleft().split(",") if rows else []
    data = fields(parts[2:])
    if parts[:2] != ["HRP", tag] or list(data) != keys.split():
        raise ValueError(f"missing or malformed HRP {tag}")
    strings = ("build", "mode", "arms", "arm", "kind")
    return {k: v if k in strings else uint(v, 32) for k, v in data.items()}


def command(rows, case, index, kind):
    r = read(rows, "CMD", "id i kind imem " + POINTS + " before after pi0 pi1")
    i = case["id"]
    if (r["id"], r["i"], r["kind"], r["imem"]) != (i, index, kind, IMEM[case["arm"], kind]):
        raise ValueError(f"wrong HRP command or IMEM at {i}/{index}")
    if (r["pi0"] | r["pi1"]) & 7 or r["before"] & 0xd != 1 or r["after"] & 0xf != 3:
        raise ValueError(f"wrong HRP PI status or SP halt at {i}/{index}")
    # A common origin makes cross-command order checkable over Count wrap.
    t = [(r[k]-case["pack0"]) % 2**32 for k in POINTS.split()]
    setup0, setup1, sp0, issued, prev, sp1, end = t
    if not setup0 < setup1 < sp0 < issued <= prev < sp1 < end <= case["charged"]:
        raise ValueError(f"wrong HRP Count order at {i}/{index}")
    # prev is issued when no live poll was observed. poll_width is an
    # observation interval, already contained in the inclusive wait.
    return dict(r, setup=setup1-setup0, submit=issued-sp0, wait=sp1-issued, total=sp1-sp0,
                poll_width=sp1-prev, wall=end-setup0)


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
        p = read(rows, "PROFILE", "id mode boot data restored fast_on fast_end fast_off window ok")
        check_profile(dict(p, **{"pass": p["id"]}), image, i)
        cases.append(sample(rows, i, arm, p["window"], cases[-1]["last"] if cases else None))
        profiles.append(p)
    terminal = END if supported else FALLBACK
    if list(rows) != [terminal]:
        raise ValueError("incomplete or extra HRP records")
    return dict(image=image, mode=mode, boot=boot, plan=plan, profiles=profiles, cases=cases,
                warmup_ids=[0, 1], measured_ids=list(range(2, len(cases))), terminal=terminal,
                timing_usable=supported, units="Count")


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.116
