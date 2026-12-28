"""Validate HVP's nine W8 consumers, in-order folds and tenth ready band."""
from collections import deque
from functools import partial

from haidass_row_pair_log import profile, read
from sc64_crossing_log import image_profile
from sc64_trace import MASK


END = "HVP,END,mode=image_c,cases=8,errors=0,restored=1"
FALLBACK = END.replace("image_c", "fallback")
BOOT = dict(build="hvp28r2", memory=8388608, schema=2, cases=8)
PLAN = dict(arms="sppsspps", bands=9, ready=10, rows=128, k=512, band=66048, cart_delta=38666240)
LANDING = (7284912, 7350960, 7417008, 6962928, 7028976, 7095024, 7161072, 7227120, 7293168, 7359216)
BAND = "id band ready0 ready1 submit queued flush wait done inv f0 f1"
PI = "id piece begin len0 len1 busy_lo idle first last"
CHECK = "dots scores raw_bad score_bad band_bad act_bad guard_bad winner ok"
GOOD = dict(raw_bad=0, score_bad=0, band_bad=0, act_bad=0, guard_bad=0, winner=1138, ok=1)
row = partial(read, prefix="HVP")


def cuts():
    """Retain the b39 cart phase and every original RDRAM lease, including the slot shift."""
    size = PLAN["band"]
    piece = 0
    for b, base in enumerate(LANDING[1:], 1):
        off = 0
        while off < size:
            cart = 39228000-PLAN["cart_delta"]+b*size+off
            n = min(0x20000-cart%0x20000, size-off)
            yield dict(piece=piece, band=b, cart=cart, dest=base+off, bytes=n)
            piece += 1
            off += n


def sample(rows, i, arm, layout, window, previous, *, prefix="HVP"):
    row = partial(read, prefix=prefix)
    summed = prefix == "HVS"
    c = row(rows, "CASE", "id arm warmup wall0 wall1 wall")

    def at(t):
        return (t-c["wall0"]) & MASK

    wall = at(c["wall1"])
    if ((c["id"], c["arm"], c["warmup"], c["wall"]) != (i, arm, int(i < (3 if summed else 2)), wall)
            or not 0 < wall < window < 2**31
            or previous is not None and not 0 < ((c["wall0"]-previous) & MASK) < 2**31):
        raise ValueError(f"wrong HVP case or wall at {i}")
    pi = [row(rows, "PI", PI) for _ in layout]
    bands = [row(rows, "BAND", BAND) for _ in range(9)]
    tail = row(rows, "TAIL", "id ready0 ready1")
    check = row(rows, "CHECK", "id "+(CHECK.replace("dots ", "dots sums ") if summed else CHECK))
    expected = dict(id=i, dots=0 if arm == "t" else 4096, scores=256, **GOOD)
    if summed:
        expected["sums"] = 256 if arm == "t" else 0
    if tail["id"] != i or check != expected:
        raise ValueError(f"wrong HVP live planes, winner, landing or guard at {i}")

    # Both paths consume the same two raw planes. On p the previous fold
    # runs after this flush, before this wait. Its time is inside the
    # submit-to-invalidate wall, never an additional charge on top of it.
    order = [c["wall0"]]
    for b, r in enumerate(bands):
        if (r["id"], r["band"]) != (i, b):
            raise ValueError(f"wrong HVP band at {i}/{b}")
        order += [r[k] for k in ("ready0", "ready1", "submit", "queued", "flush")]
        if arm != "s" and b:
            order += [bands[b-1]["f0"], bands[b-1]["f1"]]
        order += [r["wait"], r["done"], r["inv"]]
        if arm == "s" or b == 8:
            order += [r["f0"], r["f1"]]
        r.update(ready=at(r["ready1"])-at(r["ready0"]), enqueue=at(r["queued"])-at(r["submit"]),
                 flush_ticks=at(r["flush"])-at(r["queued"]), wait_ticks=at(r["done"])-at(r["wait"]),
                 invalidate=at(r["inv"])-at(r["done"]), fold=at(r["f1"])-at(r["f0"]))
    order += [tail["ready0"], tail["ready1"], c["wall1"]]
    if any(at(a) >= at(z) for a, z in zip(order, order[1:])):
        raise ValueError(f"wrong HVP submit, consume or drain order at {i}")
    tail["ready"] = at(tail["ready1"])-at(tail["ready0"])

    # One active request at a time. Each lead band opens immediately
    # before the preceding submit. PI can progress within the CPU folds,
    # waits and ready brackets. Status values only bound completion.
    last, active = 0, 0
    for j, (cut, p) in enumerate(zip(layout, pi)):
        b = cut["band"]
        prior, consumer = bands[b-1], bands[b] if b < 9 else tail
        begin, low, high, busy, idle = [at(p[k]) for k in ("begin", "len0", "len1", "busy_lo", "idle")]
        if ((p["id"], p["piece"]) != (i, j) or p["first"] & 4 or p["last"] & 7
                or not last < begin < low < high < idle < at(consumer["ready1"])):
            raise ValueError(f"wrong HVP PI issue or join at {i}/{j}")
        submit, flush, done, inv = [at(prior[k]) for k in ("submit", "flush", "done", "inv")]
        first = b != active
        if first and not at(prior["ready1"]) < begin < high < submit:
            raise ValueError(f"wrong HVP lead at {i}/{j}")
        if b >= 7 and begin <= at(bands[b-7]["f1"]):
            raise ValueError(f"premature HVP landing reuse at {i}/{b}")
        saw_busy = bool(p["first"] & 3)
        if (saw_busy and not high < busy < idle
                or not saw_busy and (p["busy_lo"] or p["first"] != p["last"])):
            raise ValueError(f"wrong HVP busy observation at {i}/{j}")
        observed = [idle] + ([busy] if saw_busy else []) + ([] if first else [begin, low, high])
        if any(t <= flush or done <= t <= inv for t in observed):
            raise ValueError(f"HVP poll during submit or invalidate at {i}/{j}")
        p.update(band=b, issue=high-begin, saw_busy=saw_busy)
        last, active = idle, b
    return dict(c, pi=pi, bands=bands, tail=tail, check=check, clear=wall-at(tail["ready1"]))


def boot_handoff(rows, image, supported, *, arm=None):
    """The untimed audit uses boot timing and never enters a fast profile."""
    keys = "mode tuple pi_before pi_after armed fast trace pi_irq_before pi_irq_after ok"
    if arm is not None:
        r = read(rows, "AUDIT_RESTORE", "arm "+keys, prefix="HVS")
        if r["arm"] != arm:
            raise ValueError("wrong HVS audit arm order")
    else:
        r = row(rows, "AUDIT_RESTORE", keys)
    if (r["mode"] != "boot" or r["tuple"] != image["boot"] or r["armed"] or r["ok"] != 1
            or (r["pi_before"] | r["pi_after"]) & 15
            or r["pi_irq_before"] not in (0, 1) or r["pi_irq_before"] != r["pi_irq_after"]):
        raise ValueError("wrong HVP audit boot timing, PI status or IRQ restoration")
    if supported:
        if (r["fast"] >> 16, r["trace"] >> 16) != (0x5b00, 0x0800):
            raise ValueError("wrong HVP audit endpoint state")
    elif r["fast"] or r["trace"]:
        raise ValueError("unexpected HVP fallback endpoint")
    return r


def verify(lines):
    rows = deque(lines)
    image, mode, supported = image_profile(rows, "HVP")
    boot = row(rows, "BOOT", " ".join(BOOT))
    plan = row(rows, "PLAN", " ".join(PLAN))
    layout = [row(rows, "CUT", "piece band cart dest bytes") for _ in range(14)]
    if boot != BOOT or plan != PLAN or layout != list(cuts()):
        raise ValueError("wrong HVP guest, cart phase, landing or cut order")
    profiles, cases = [], []
    for i, arm in enumerate(plan["arms"]):
        p = profile(rows, "HVP", image, i)
        cases.append(sample(rows, i, arm, layout, p["window"], cases[-1]["wall1"] if cases else None))
        profiles.append(p)
    handoff = boot_handoff(rows, image, supported)
    audit = row(rows, "AUDIT", "bands "+CHECK)
    if audit != dict(bands=9, dots=18432, scores=1152, **GOOD):
        raise ValueError("wrong HVP untimed full audit")
    terminal = END if supported else FALLBACK
    if list(rows) != [terminal]:
        raise ValueError("incomplete or extra HVP records")
    return dict(image=image, mode=mode, boot=boot, plan=plan, cuts=layout, profiles=profiles,
                cases=cases, audit_restore=handoff, audit=audit, warmup_ids=[0, 1], measured_ids=list(range(2, 8)),
                terminal=terminal, timing_usable=supported, units="Count")


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.241
# HVP schema 2 · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.249
