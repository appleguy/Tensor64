"""Validate the two-cut RSPQ/PI reissue guest, including its real observation order."""
from collections import deque

from haidass_row_pair_log import profile
from sc64_crossing_log import image_profile
from sc64_trace import fields, uint


END = "HPI,END,mode=image_c,cases=28,errors=0,restored=1"
FALLBACK = END.replace("image_c", "fallback")
BOOT = dict(build="hpi28r1", memory=8388608, schema=1, cases=28)
PLAN = dict(arms="cscssccssccssc", k=512, outputs=224, codes=7268400, scales=7325744,
            act=7507952, sums=7508976, out=7499120, next=7326192, bytes=57792)
CUTS = (("held", 0, 6142080, 7326192, 18304), ("held", 1, 6160384, 7344496, 39488),
        ("split", 0, 6265920, 7326192, 25536), ("split", 1, 6291456, 7351728, 32256))
KEYS = dict(IMAGE="mode boot tuned fast_raw trace_raw ok", BOOT=" ".join(BOOT),
            PLAN=" ".join(PLAN), CUT="pool piece cart dest bytes",
            PROFILE="id mode boot data restored fast_on fast_end fast_off window ok",
            CASE="id pool arm warmup moved polls wall0 wall1 wall work tail",
            SP="id call wb queued flush done output",
            PI="id piece begin len0 len1 prev idle first last",
            POLL="id n target stamp end pi done",
            CHECK="id words raw_bad out_bad pi_bad carrier_bad act_bad guard_bad ok")


def read(rows, tag, case=None):
    parts = rows.popleft().split(",") if rows else []
    data = fields(parts[2:])
    if parts[:2] != ["HPI", tag] or list(data) != KEYS[tag].split():
        raise ValueError(f"missing or malformed HPI {tag} at {case}")
    x = {k: v if k in ("build", "arms", "pool", "arm") else uint(v, 32) for k, v in data.items()}
    if case is not None and x["id"] != case:
        raise ValueError(f"wrong HPI {tag} id at {case}")
    return x


def sample(rows, i, window, previous):
    c = read(rows, "CASE", i)
    pool, slot = divmod(i, 14)
    arm = PLAN["arms"][slot]
    if ((c["pool"], c["arm"], c["warmup"]) != (("held", "split")[pool], arm, int(slot < 2))
            or c["polls"] > (5 if arm == "s" else 0)):
        raise ValueError(f"wrong HPI pool, arm, warmup or sample count at {i}")
    sp = read(rows, "SP", i)
    pi = [read(rows, "PI", i) for _ in range(2)]
    samples = [read(rows, "POLL", i) for _ in range(c["polls"])]
    check = read(rows, "CHECK", i)
    if check != dict(id=i, words=224, raw_bad=0, out_bad=0, pi_bad=0, carrier_bad=0,
                     act_bad=0, guard_bad=0, ok=1):
        raise ValueError(f"HPI arithmetic, carrier, PI or guard failed at {i}")

    def at(t):
        return (t-c["wall0"]) % 2**32

    wall = at(c["wall1"])
    call, wb, queued, flush, done, output = (at(sp[k]) for k in KEYS["SP"].split()[1:])
    if (not 0 < call < wb < queued < flush < done < output < wall < window < 2**31
            or (c["wall"], c["work"], c["tail"]) != (wall, output-call, wall-output)
            or previous is not None and not 0 < (c["wall0"]-previous) % 2**32 < 2**31):
        raise ValueError(f"wrong HPI wall or RSPQ clocks at {i}")
    a, b = pi
    for j, p in enumerate(pi):
        begin, lo, hi, prev, idle = (at(p[k]) for k in ("begin", "len0", "len1", "prev", "idle"))
        if (p["piece"] != j or p["first"] & 4 or p["last"] & 7
                or not begin < lo < hi <= prev < idle < wall):
            raise ValueError(f"wrong HPI PI issue, join or status at {i}/{j}")
    if a["begin"] != c["wall0"] or at(a["len1"]) >= call:
        raise ValueError(f"wrong HPI first launch at {i}")

    # The stamp precedes PI_STATUS, then comes syncpoint_check, then end.
    # An unresolved fence need not imply the SP is still executing.
    cursor, last_busy, observed, moved = flush, at(a["len1"]), False, False
    for n, p in enumerate(samples):
        stamp, end = at(p["stamp"]), at(p["end"])
        if ((p["n"], p["target"]) != (n, 17675+2048*n) or p["pi"] & 4 or p["done"] > 1
                or not cursor < stamp < end < done or not p["target"] <= stamp-call <= 26705):
            raise ValueError(f"wrong HPI poll clocks or status at {i}/{n}")
        observed = not p["pi"] & 3
        if observed or p["done"]:
            if n+1 != len(samples):
                raise ValueError(f"HPI poll after terminal observation at {i}/{n}")
        if observed:
            if (a["idle"], a["last"]) != (p["end"], p["pi"]):
                raise ValueError(f"wrong HPI first clear observation at {i}")
            moved = not p["done"] and end-call <= 26769
        else:
            last_busy = stamp
        cursor = end
    # A missing sample is possible only if the CPU reached the next
    # target too late, the prior sample observed clear, or the fence returned.
    if (arm == "s" and len(samples) < 5 and not observed and not (samples and samples[-1]["done"])
            and done-call <= 26705):
        raise ValueError(f"truncated HPI sparse schedule at {i}")
    if (at(a["prev"]) != last_busy and (observed or at(a["prev"]) <= output)
            or not observed and at(a["idle"]) <= output):
        raise ValueError(f"wrong HPI first drain at {i}")
    begin, issued, idle = at(b["begin"]), at(b["len1"]), at(b["idle"])
    if (c["moved"] != int(moved) or begin <= at(a["idle"]) or idle <= output
            or moved and issued >= done or not moved and begin <= output
            or b["prev"] != b["len1"] and at(b["prev"]) <= output):
        raise ValueError(f"wrong HPI second issue or drain at {i}")
    return dict(c, sp=sp, pi=pi, samples=samples, check=check, launch=call,
                writeback=wb-call, enqueue=queued-wb, flush=flush-queued,
                fence=done-flush, unpack=output-done,
                poll_ticks=sum(at(p["end"])-at(p["stamp"]) for p in samples),
                issue=issued-begin, issue_at=begin, len_at=issued,
                pi0_observed=at(a["idle"]), pi0_polled=observed,
                deferred_launch=max(0, issued-output), drain=idle-max(issued, output),
                clear=wall-idle)


def verify(lines):
    rows = deque(lines)
    image, mode, supported = image_profile(rows, "HPI")
    boot, plan = read(rows, "BOOT"), read(rows, "PLAN")
    cuts = [read(rows, "CUT") for _ in CUTS]
    if boot != BOOT or plan != PLAN or tuple(tuple(c.values()) for c in cuts) != CUTS:
        raise ValueError("wrong HPI guest, cut layout or order")
    profiles, cases = [], []
    for i in range(boot["cases"]):
        p = profile(rows, "HPI", image, i)
        cases.append(sample(rows, i, p["window"], cases[-1]["wall1"] if cases else None))
        profiles.append(p)
    terminal = END if supported else FALLBACK
    if list(rows) != [terminal]:
        raise ValueError("incomplete or extra HPI records")
    return dict(image=image, mode=mode, boot=boot, plan=plan, cuts=cuts, profiles=profiles,
                cases=cases, warmup_ids=[c["id"] for c in cases if c["warmup"]],
                measured_ids=[c["id"] for c in cases if not c["warmup"]],
                terminal=terminal, timing_usable=supported, units="Count")


# Author · sd_recovery · Codex GPT-6 · 01a2b64e-7ed9-7473-a979-2f4342a0c472 · trial-dlq.12.45.24.207
