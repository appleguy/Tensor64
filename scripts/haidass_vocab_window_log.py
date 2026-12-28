"""Verify the HVW two-band W8 window and its three raw PI transfers.

Each piece pays the turn after the last drain, issue through LEN, the W and
F brackets, intervening gaps and the observed join. The last clear closes
the wall. W includes queueing and waiting. Its duration cannot identify an
exact PI completion time or an exclusive RSP service time.
"""
from collections import deque
from functools import partial

from haidass_row_pair_log import profile, read
from sc64_crossing_log import image_profile
from sc64_trace import MASK


END = "HVW,END,mode=image_c,cases=12,errors=0,restored=1"
FALLBACK = END.replace("image_c", "fallback")
BOOT = dict(build="hvw28r1", memory=8388608, schema=1, cases=12)
PLAN = dict(arms="odggdoodggdo", rows=128, k=512, band=66048, preload=7284912, cart_delta=38666240)
# The dispatch-only control uses the original cuts. Entries name the work
# bracketed by each LEN and the first status poll, in execution order.
WORK = {"o": (("w0",), ("f0",), ("w1", "f1")),
        "d": ((), ("w0",), ("f0", "w1", "f1")),
        "g": ((), ("w0", "f0"), ("w1", "f1"))}
row = partial(read, prefix="HVW")


def cuts():
    # Preserve the physical page phase of b39. Band zero is resident and
    # piece zero ends on a page boundary. Only old piece two exceeds 64 KiB.
    for mode, sizes in (("old", (27552, 38496, 66048)), ("group", (27552, 53248, 51296))):
        offset = PLAN["band"]
        for piece, size in enumerate(sizes):
            yield dict(mode=mode, piece=piece, cart=39228000-PLAN["cart_delta"]+offset,
                       dest=PLAN["preload"]+offset, bytes=size)
            offset += size


def sample(rows, i, arm, window, previous):
    c = row(rows, "CASE", "id arm warmup wall0 wall1 wall")

    def at(t):
        return (t-c["wall0"]) & MASK

    wall = at(c["wall1"])
    if ((c["id"], c["arm"], c["warmup"], c["wall"]) != (i, arm, int(i < 3), wall)
            or not 0 < wall < window < 2**31
            or previous is not None and not 0 < ((c["wall0"]-previous) & MASK) < 2**31):
        raise ValueError(f"wrong HVW arm, warmup, wall or profile at {i}")

    pi = [row(rows, "PI", "id piece begin len0 len1 join0 busy_lo idle first last") for _ in range(3)]
    work = {}
    for b in range(2):
        for label, keys in (("w", "begin queued flush done end"), ("f", "begin end")):
            r = row(rows, label.upper(), "id band " + keys)
            t = [at(r[k]) for k in keys.split()]
            if (r["id"], r["band"]) != (i, b) or any(a >= z for a, z in zip(t, t[1:])):
                raise ValueError(f"wrong HVW {label} order at {i}/{b}")
            if label == "w":
                r.update(submit=t[1]-t[0], flush_ticks=t[2]-t[1], wait=t[3]-t[2], invalidate=t[4]-t[3])
            work[label+str(b)] = dict(r, total=t[-1]-t[0])

    last = 0
    for j, (p, tasks) in enumerate(zip(pi, WORK[arm])):
        begin, lo, hi, join, idle = (at(p[k]) for k in ("begin", "len0", "len1", "join0", "idle"))
        if ((p["id"], p["piece"]) != (i, j) or not begin < lo < hi < join < idle < wall
                or (begin != 0 if j == 0 else begin <= last) or p["first"] & 4 or p["last"] & 7):
            raise ValueError(f"wrong HVW issue, join or status at {i}/{j}")
        # first is sampled only at drain. When the first poll is idle,
        # last is the very same read. Busy is disambiguated even at wrap.
        busy = bool(p["first"] & 3)
        if (busy and not join <= at(p["busy_lo"]) < idle
                or not busy and (p["busy_lo"] or p["first"] != p["last"])):
            raise ValueError(f"wrong HVW busy observation at {i}/{j}")
        cursor, ticks = hi, 0
        for name in tasks:
            r = work[name]
            if not cursor < at(r["begin"]) < at(r["end"]) < join:
                raise ValueError(f"misplaced HVW {name} at {i}/{j}")
            r["piece"] = j
            cursor = at(r["end"])
            ticks += r["total"]
        p.update(issue=hi-begin, work=ticks, join=idle-join, gaps=join-hi-ticks,
                 turn=begin-last, saw_busy=busy)
        last = idle

    check = row(rows, "CHECK", "id dots scores raw_bad score_bad band_bad act_bad guard_bad winner ok")
    if check != dict(id=i, dots=4096, scores=256, raw_bad=0, score_bad=0, band_bad=0,
                     act_bad=0, guard_bad=0, winner=146, ok=1):
        raise ValueError(f"HVW output, carrier or guard failed at {i}")
    return dict(c, pi=pi, w=[work["w0"], work["w1"]], f=[work["f0"], work["f1"]],
                clear=wall-last, check=check)


def verify(lines):
    rows = deque(lines)
    image, mode, supported = image_profile(rows, "HVW")
    boot, plan = row(rows, "BOOT", " ".join(BOOT)), row(rows, "PLAN", " ".join(PLAN))
    layout = [row(rows, "CUT", "mode piece cart dest bytes") for _ in range(6)]
    if boot != BOOT or plan != PLAN or layout != list(cuts()):
        raise ValueError("wrong HVW build, plan or cuts")
    cases, profiles = [], []
    for i, arm in enumerate(plan["arms"]):
        p = profile(rows, "HVW", image, i)
        cases.append(sample(rows, i, arm, p["window"], cases[-1]["wall1"] if cases else None))
        profiles.append(p)
    terminal = END if supported else FALLBACK
    if list(rows) != [terminal]:
        raise ValueError("incomplete or extra HVW records")
    return dict(image=image, mode=mode, boot=boot, plan=plan, cuts=layout, profiles=profiles,
                cases=cases, warmup_ids=[0, 1, 2], measured_ids=list(range(3, 12)),
                terminal=terminal, timing_usable=supported, units="Count")


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.233
