"""Eight-request image C study. Guest release is always the observed HEAD.

Use raw marker intersections only for cross-domain endpoints and enumerate
ordered Type 5 pulses only if both engines supply all eight closed pairs.
"""
from collections import deque
from statistics import mean, median

import q8_sd_engine as engine
import q8_sd_log as sd
import sc64_trace as trace

PLAN = "SDOV,STREAM_PLAN,jobs=8,sectors=16,control=0x09,vi_target=178,polls=4/50,gap_us=50"
END = "SDOV,END,mode=image_c,cases=32,errors=0"
JOBS = 8
MASK = trace.MASK
pop = engine._pop


def _profile(cap, origin, releases):
    info = engine._levels(cap)
    if info["problems"]:
        return info
    dma, dat = (info[k]["pulses_ns"] for k in ("dma", "dat"))
    if (info["error_seen"] or any(info[k]["open_ns"] is not None for k in ("dma", "dat"))
            or len(dma) != JOBS or len(dat) != JOBS
            or any(max(u, v) >= min(x, y) for (u, x), (v, y) in zip(dma, dat))):
        info["problems"].append("unresolved SD pulse attribution")
        return info
    durations = [b-a for a, b in dat]
    spacing = [next_start-start for (start, _), (next_start, _) in zip(dat, dat[1:])]
    info.update(dat_ns=durations, spacing_ns=spacing, mean_later_dat_ns=mean(durations[1:]),
                mean_spacing_ns=mean(spacing), first_dat_ns=durations[0])
    try:
        a, b = cap.alignment(origin)
    except ValueError as exc:
        info["problems"].append(str(exc))
        return info
    tails = []
    for (_, off_dma), (_, off_dat), (lo, hi) in zip(dma, dat, releases):
        end = max(off_dma, off_dat)
        tails.append([trace.stamp_ns(lo, 0)-end-b, trace.stamp_ns(hi, 0)-end-a])
    info.update(origin_count=origin, offset_ns=(a, b), release_tail_ns=tails)
    return info


def _treatment(n):
    block, pos = divmod(n, 4)
    arm = ((0, 1, 3, 2)[pos if n < 16 else 3-pos] + block) % 4
    return {"case": f"s{n:02d}", "pass": block % 4, "paced": arm & 1,
            "adjacent": arm >> 1, "poll_us": 4 if n < 16 else 50,
            "on": int(block % 4 in (1, 2))}


def _case(rows, n):
    r = sd.record(pop(rows), "STREAM", "case pass paced adjacent poll_us on vi_in vi_out "
                  "setup_lo setup_hi start polls reg stable clear")
    name = r["case"]
    expected = _treatment(n)
    if (any(r[k] != v for k, v in expected.items()) or r["clear"] != 1 or
            r["vi_in"] not in (178, 179) or r["vi_out"] >= 1024 or not 1 <= r["polls"] <= 2048):
        raise ValueError(f"{name}: wrong treatment, phase or shutdown")
    origin = r["start"]

    def interval(rec):
        return tuple((rec[k]-origin) & MASK for k in ("lo", "hi"))

    posts = []
    for tail in (range(1, JOBS+1) if r["paced"] else (JOBS,)):
        p = sd.record(pop(rows), "SUBMIT", "case tail lo hi")
        if (p["case"], p["tail"]) != (name, tail):
            raise ValueError(f"{name}: wrong publication")
        posts.append(interval(p))
    marks = [pop(rows), pop(rows)]
    first, last = (engine._mark(row, name, tag) for row, tag in zip(marks, engine.TAGS))
    begin, ready, m0, m1 = ((origin-t) & MASK for t in (r["setup_lo"], r["setup_hi"], *first))
    end0, end1 = ((t-origin) & MASK for t in last)
    if not (2**31 > begin > ready >= m0 > m1 and 0 < end0 < end1 < 2**31 and not posts[0][0]):
        raise ValueError(f"{name}: setup and mark order")

    polls, releases, gaps, batches, turns = [], [], [], [], []
    sent = head = prev = busy = stopping = 0
    for index in range(r["polls"]):
        publish = head == sent
        if publish:
            if head == JOBS:
                raise ValueError(f"{name}: polling after completion")
            start, finish = posts[head]
            if not prev <= start < finish < end0:
                raise ValueError(f"{name}: publication order")
            if head:
                if start - prev < 2343:  # 50 us at 46.875 MHz, rounded down
                    raise ValueError(f"{name}: missing paced wait")
                gaps.append((start-prev, finish-start))
            sent = head + 1 if r["paced"] else JOBS
            prev = finish
        p = sd.record(pop(rows), "POLL", "case index lo hi status")
        lo, hi = interval(p)
        raw = p["status"]
        seen = raw >> 16 & 63
        if ((p["case"], p["index"]) != (name, index) or not prev <= lo < hi <= end0
                or raw >> 28 != 8 or raw & 63 != sent or not head <= seen <= sent
                or seen == sent and raw & 0x8000):
            raise ValueError(f"{name}: invalid poll or head")
        # Retain the lo of the last poll with no *further* advance. Never
        # invent an individual media completion time inside a poll batch.
        if not publish:
            turns.append(lo-polls[-1][0])
        if seen != head:
            lower = start if publish else polls[-1][0]
            releases.extend([(lower, hi)] * (seen-head))
            batches.append(seen-head)
        busy += bool(raw & 0x8000)
        stopping += (raw >> 24 & 15) == 11
        polls.append((lo, hi, raw))
        head, prev = seen, hi
    if head != JOBS:
        raise ValueError(f"{name}: incomplete list")
    first_hi = releases[0][1]
    excluded = sum(a+b for a, b in gaps)
    later = (prev-first_hi-excluded)/(JOBS-1)
    item = dict(**expected, start=origin, vi_in=r["vi_in"], vi_out=r["vi_out"],
                setup_count=begin-ready, posts=posts, polls=polls, releases=releases, batches=batches,
                paced_gap_and_post=gaps, excluded_gap_count=excluded, busy_polls=busy,
                stop_wait_polls=stopping, median_turn=median(turns) if turns else None,
                wall_count=prev, first_count=first_hi-posts[0][1], post_to_last=prev-posts[0][1],
                later_count=later, mean_head_width=mean(b-a for a, b in releases))
    if r["on"]:
        item["trace"] = engine._trace(rows, marks, r, releases, _profile)
    elif r["reg"] or r["stable"]:
        raise ValueError(f"{name}: recorder active in off arm")
    return item


def _totals(cases):
    totals = []
    for poll in (4, 50):
        for adjacent in (0, 1):
            for paced in (0, 1):
                group = [c for c in cases if (c["poll_us"], c["adjacent"], c["paced"]) ==
                         (poll, adjacent, paced)]
                on = [c for c in group if c["on"]]
                off = [c for c in group if not c["on"]]
                traced = [c["trace"] for c in on if not c["trace"]["problems"]]
                item = dict(poll_us=poll, adjacent=adjacent, paced=paced, clean=len(traced),
                            off_later_count=mean(c["later_count"] for c in off),
                            on_later_count=mean(c["later_count"] for c in on),
                            stop_wait_polls=sum(c["stop_wait_polls"] for c in group))
                for key in ("post_to_last", "first_count", "wall_count", "later_count",
                            "excluded_gap_count", "mean_head_width"):
                    item[key] = mean(c[key] for c in group)
                for key in ("first_dat_ns", "mean_later_dat_ns", "mean_spacing_ns"):
                    item[key] = mean(t[key] for t in traced) if traced else None
                totals.append(item)
    return totals


def verify(lines):
    rows = deque(lines)
    if pop(rows) != sd.BOOT or pop(rows) != PLAN:
        raise ValueError("unexpected SD stream plan")
    if lines[-1] == sd.FALLBACK:
        reason = sd.record(pop(rows), "UNSUPPORTED", "reason")["reason"]
        if reason not in sd.REASONS | {"recorder_not_idle"} or len(rows) != 1:
            raise ValueError("invalid stream fallback")
        return dict(mode="fallback", reason=reason, timing_usable=False)
    f = sd.record(pop(rows), "FILE", "lba sectors contiguous block")
    warm = sd.record(pop(rows), "STREAM_WARM", "prefill_job bytes distinct")
    if (not 0 < f["lba"] <= 2**32-2448 or (f["sectors"], f["contiguous"], f["block"]) != (2448, 1, 1)
            or (warm["bytes"], warm["distinct"]) != (65536, 1)
            or not 8 <= warm["prefill_job"] <= 145 or warm["prefill_job"] % JOBS):
        raise ValueError("invalid source extent or stale-read control")
    cases = [_case(rows, n) for n in range(32)]
    if pop(rows) != END or rows:
        raise ValueError("unexpected stream terminal")
    return dict(mode="image_c", timing_usable=True, lba=f["lba"], prefill_job=warm["prefill_job"],
                cases=cases, summary=_totals(cases))
