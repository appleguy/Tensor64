"""One same-sector SD request at a time, with interleaved recorder controls.

Keep guest release intervals separate from image C Type 5 levels. These levels
sample the raw DMA and DAT engines, never the collector or CMD12 completion.
"""
from collections import deque
from statistics import mean

import q8_sd_log as sd
import sc64_trace as trace

PLAN = "SDOV,ENGINE_PLAN,paths=list16/stock16/list1,control=0x09,vi_target=178,poll_us=4"
WARM = "SDOV,WARM,paths=3,distinct=1,bytes=8192"
ARMS = ("list16", "stock16", "list1")
TAGS = (0x6201, 0x6202)
MASK = trace.MASK


def _pop(rows):
    if not rows:
        raise ValueError("truncated SD engine record")
    return rows.popleft()


def _mark(row, name, tag):
    prefix, case, *parts = row.split(",")
    fields = trace.fields(parts)
    if ((prefix, case) != ("MARK", name) or set(fields) != {"tag", "lo", "hi"}
            or trace.uint(fields["tag"], 16) != tag):
        raise ValueError(f"{name}: wrong marker")
    return tuple(trace.uint(fields[k], 32) for k in ("lo", "hi"))


def _level(states, mask):
    """Complete observed pulses only. Do not assume a high initial level is a rise."""
    begin = None
    pulses = []
    for at, state in states:
        if state & mask:
            if begin is None:
                begin = at
        elif begin is not None:
            pulses.append((begin, at))
            begin = None
    return dict(pulses_ns=pulses, open_ns=begin,
                occupied_ns=sum(b-a for a, b in pulses) if pulses and begin is None else None)


def _levels(cap):
    info = cap.summary()
    info["states_ns"] = [(e.ns, e.value) for e in cap.events if e.kind == 5]
    if cap.problems:
        return info
    markers = [(e.value, e.ns) for e in cap.events if e.kind == 4 and e.value]
    if [v for v, _ in markers] != list(TAGS):
        info["problems"].append("missing or unexpected trace markers")
        return info
    left, right = (at for _, at in markers)
    states = [(at, v) for at, v in info["states_ns"] if left <= at <= right]
    # The request is issued only after an idle prefill and the opening marker.
    # Ignore the implicit tag zero from arming. Keep any out-of-window SD activity.
    before = [v for at, v in info["states_ns"] if at < left]
    if before and before[-1] & 7:
        info["problems"].append("request starts during SD activity")
        return info
    info["error_seen"] = any(v & 8 for _, v in info["states_ns"])
    info["coalesced_ns"] = [at for (at, v), (_, prev) in zip(states, [(left, 0)] + states)
                            if (v ^ prev) & ((v ^ prev)-1)]
    dma, dat, stop = (_level(states, mask) for mask in (1, 2, 4))
    info.update(dma=dma, dat=dat, clock_stop=stop)
    return info


def _profile(cap, origin, release):
    info = _levels(cap)
    if info["problems"]:
        return info
    dma, dat = info["dma"], info["dat"]
    # Multiple pulses have a valid observed occupancy but no unique request edge.
    if info["error_seen"] or any(len(p["pulses_ns"]) != 1 or p["open_ns"] is not None
                                 for p in (dma, dat)):
        info["problems"].append("unresolved DMA or DAT edges")
        return info
    (d0, d1), (b0, b1) = dma["pulses_ns"][0], dat["pulses_ns"][0]
    info.update(dma_to_dat_ns=b0-d0, dat_end_to_dma_end_ns=d1-b1)
    try:
        a, b = cap.alignment(origin)
    except ValueError as exc:
        info["problems"].append(str(exc))
        return info
    end = max(d1, b1)
    r0, r1 = (trace.stamp_ns(t, 0) for t in release)
    info.update(origin_count=origin, offset_ns=(a, b),
                submit_to_dma_ns=(d0+a, d0+b), submit_to_dat_ns=(b0+a, b0+b),
                visible_end_ns=(end+a, end+b), release_tail_ns=(r0-end-b, r1-end-a))
    return info


def _trace(rows, marks, r, release, profile=_profile, *, control=0x09):
    name = r["case"]
    header = _pop(rows)
    if not header.startswith(f"TRC,{name},"):
        raise ValueError(f"{name}: missing recorder header")
    block = [*marks, header]
    while rows and rows[0].startswith("TE "):
        block.append(_pop(rows))
    cap = trace.parse(block)[name]
    if (cap.control != control or cap.declared != len(cap.events) or
            any(e.kind not in (0, 4, 5) for e in cap.events)):
        raise ValueError(f"{name}: wrong trace mode or length")
    if r["stable"] != 1:
        if r["stable"] or cap.declared:
            raise ValueError(f"{name}: invalid recorder snapshot")
        return dict(problems=["unstable recorder snapshot"])
    expected = 0x8000 | (int(cap.lost) << 14) | (int(cap.full) << 13) | (0x800 + 2*cap.declared)
    if r["reg"] != expected:
        raise ValueError(f"{name}: unexpected recorder status")
    return profile(cap, r["start"], release)


def _done(raw, stock):
    if stock:
        if raw >> 31:
            return False
        if raw & (1 << 30):
            raise ValueError("stock SD command failed")
        return True
    head = (raw >> 16) & 63
    if (raw >> 28 != 8 or raw & 63 != 1 or head > 1 or head and raw & 0x8000):
        raise ValueError("unexpected list status")
    return head == 1


def _case(rows, arm, index):
    name = f"{arm}_{index}"
    stock, sectors, on = arm == "stock16", 1 if arm == "list1" else 16, index in (1, 2)
    r = sd.record(_pop(rows), "ENGINE",
                  "case stock sectors on vi_in vi_out setup_lo setup_hi start posted polls reg stable clear")
    if ((r["case"], r["stock"], r["sectors"], r["on"], r["clear"]) != (name, stock, sectors, on, 1)
            or not 1 <= r["polls"] <= 2048 or r["vi_in"] not in (178, 179)
            or not 178 <= r["vi_out"] <= 1023):
        raise ValueError(f"{name}: wrong engine case or VI start")
    marks = [_pop(rows), _pop(rows)]
    first, last = (_mark(row, name, tag) for row, tag in zip(marks, TAGS))
    origin = r["start"]
    setup, ready, m0, m1 = ((origin-t) & MASK for t in (r["setup_lo"], r["setup_hi"], *first))
    posted, end_lo, end_hi = ((t-origin) & MASK for t in (r["posted"], *last))
    if not (2**31 > setup > ready >= m0 > m1 and 0 < posted < end_lo < end_hi < 2**31):
        raise ValueError(f"{name}: setup/marker order")
    polls = []
    previous = posted
    for i in range(r["polls"]):
        p = sd.record(_pop(rows), "POLL", "case index lo hi status")
        lo, hi = ((p[k]-origin) & MASK for k in ("lo", "hi"))
        if ((p["case"], p["index"]) != (name, i) or not previous <= lo < hi <= end_lo or
                _done(p["status"], stock) != (i == r["polls"]-1)):
            raise ValueError(f"{name}: poll order or completion")
        previous = hi
        polls.append((lo, hi, p["status"]))
    release = (polls[-2][0] if len(polls) > 1 else 0, previous)
    item = dict(case=name, arm=arm, on=on, sectors=sectors, start=origin,
                vi_in=r["vi_in"], vi_out=r["vi_out"], setup_count=setup-ready,
                post_count=posted, release_count=release, wall_count=previous,
                post_to_observation_count=previous-posted, polls=polls)
    if on:
        item["trace"] = _trace(rows, marks, r, release)
    elif r["reg"] or r["stable"]:
        raise ValueError(f"{name}: unexpected recording")
    return item


def _summary(items):
    off, on = ([c for c in items if c["on"] == active] for active in (False, True))
    clean = [c["trace"] for c in on if not c["trace"]["problems"]]
    a, b = (mean(c["wall_count"] for c in cases) for cases in (off, on))
    brackets = [tuple(mean(c["release_count"][i] for c in cases) for i in (0, 1))
                for cases in (off, on)]
    diff = (brackets[1][0]-brackets[0][1], brackets[1][1]-brackets[0][0])
    return dict(off_count=a, on_count=b, on_minus_off_count=b-a, on_minus_off_bracket=diff,
                mean_setup_count=mean(c["setup_count"] for c in items),
                mean_post_to_observation_count=mean(c["post_to_observation_count"] for c in items),
                clean_traces=len(clean),
                dat_ns=mean(t["dat"]["occupied_ns"] for t in clean) if clean else None,
                dma_ns=mean(t["dma"]["occupied_ns"] for t in clean) if clean else None,
                release_tail_ns=tuple(mean(t["release_tail_ns"][i] for t in clean)
                                      for i in (0, 1)) if clean else None)


def verify(lines):
    rows = deque(lines)
    if _pop(rows) != sd.BOOT or _pop(rows) != PLAN:
        raise ValueError("unexpected SD engine plan")
    if lines[-1] == sd.FALLBACK:
        reason = sd.record(_pop(rows), "UNSUPPORTED", "reason")["reason"]
        if reason not in sd.REASONS | {"recorder_not_idle"} or len(rows) != 1:
            raise ValueError("invalid SD engine fallback")
        return dict(mode="fallback", reason=reason, timing_usable=False)
    f = sd.record(_pop(rows), "FILE", "lba sectors contiguous block")
    if (not 0 < f["lba"] <= 2**32-2448 or (f["sectors"], f["contiguous"], f["block"]) != (2448, 1, 1)
            or _pop(rows) != WARM):
        raise ValueError("invalid source extent or readback warmup")
    cases = [_case(rows, arm, index) for arm in ARMS for index in range(4)]
    if _pop(rows) != sd.CADENCE_END or rows:
        raise ValueError("unexpected SD engine terminal")
    summary = {arm: _summary([c for c in cases if c["arm"] == arm]) for arm in ARMS}
    return dict(mode="image_c", timing_usable=True, lba=f["lba"], cases=cases, summary=summary)
