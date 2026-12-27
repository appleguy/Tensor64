"""Offline verifier and guest Count observations for the image C SD experiment.

Each finite run compares two release fences on the same contiguous, read-only
extent. A HEAD event timestamps observation of a batch, never media completion.
"""
from statistics import mean

from sc64_trace import MASK, fields, uint

BOOT = "SDOV,BOOT,scratch=0x02000000,sd_bytes=1253376,rom_offset=0x00060000,vi=320x128x16"
END = "SDOV,END,mode=image_c,cases=8,errors=0"
CADENCE_END = "SDOV,END,mode=image_c,cases=12,errors=0"
CADENCE_PLAN = "SDOV,CADENCE_PLAN,background=2097152,bursts=16384/32768/65536,guard=16"
INTERVALS = (16384, 32768, 65536)
FALLBACK = "SDOV,END,mode=fallback,cases=0,errors=0"
CASES = ("full0", "band1", "band2", "full3")
SIZES = (52224,) * 16 + (34816,) * 12
JOBS, JOB_BYTES, CREDITS = 153, 8192, 63
BASE, BG_OFFSET, BURST, PAGE = 0x02000000, 0x60000, 65536, 131072
REASONS = {"sc64_signature", "list_unsupported", "expansion_pak", "rdram_allocation",
           "sd_status", "sd_mount", "sd_block_address", "file_open", "extent",
           "oracle_read", "file_close"}


def record(line, tag, keys):
    cols = line.split(",")
    if cols[:2] != ["SDOV", tag]:
        raise ValueError(f"expected SDOV {tag}")
    data = fields(cols[2:])
    if set(data) != set(keys.split()):
        raise ValueError(f"incorrect fields for {tag}")
    return {k: v if k in ("case", "kind", "reason") else uint(v, 32)
            for k, v in data.items()}


def trial(rows, name, bg, lba, stride=BURST):
    header = record(next(rows, ""), "CASE", "case bg lba start")
    if (header["case"], header["bg"], header["lba"]) != (name, bg, lba):
        raise ValueError("changed extent or incorrect case order")
    origin = header["start"]
    observed, published, ready, pi = [], [], [], []
    issued = poll_busy = head_batches = last = background = part = offset = 0
    cut = SIZES[0]
    for line in rows:
        tag = line.split(",", 2)[1] if line.startswith("SDOV,") else ""
        extra = {"PUB": "first jobs lo hi", "HEAD": "first jobs lo hi head",
                 "PI": "kind index part offset bytes start end",
                 "CASE_END": "end issue observe total polls sd_bad pi_bad disarmed overflow errors"}
        if tag not in extra:
            raise ValueError("unexpected SD overlap event")
        r = record(line, tag, "case bg " + extra[tag])
        if (r["case"], r["bg"]) != (name, bg):
            raise ValueError("interleaved SD overlap cases")
        if tag == "CASE_END":
            break
        lo, hi = ("start", "end") if tag == "PI" else ("lo", "hi")
        start, end = ((r[k] - origin) & MASK for k in (lo, hi))
        if not last <= start < end < 2**31:
            raise ValueError("unordered or invalid guest interval")
        last = end
        sent, seen = len(published), len(observed)
        room = min(CREDITS - (sent - seen), JOBS - sent)
        if tag == "PUB":
            if not room or (r["first"], r["jobs"]) != (sent, room):
                raise ValueError("wrong publication or ring overrun")
            published.extend([end] * room)
            issued += end - start
        elif tag == "HEAD":
            n = r["jobs"]
            if (r["first"] != seen or not 0 < n <= sent - seen or
                    r["head"] != (seen + n) % 64):
                raise ValueError("invalid observed progress")
            observed.extend([end] * n)
            poll_busy += end - start
            head_batches += 1
        else:
            if room:
                raise ValueError("PI before pending refill")
            allow = seen == JOBS if name.startswith("full") else seen * JOB_BYTES >= cut
            index = len(ready)
            if index < len(SIZES) and allow:
                n = min(cut - offset, BURST, PAGE - (BASE + offset) % PAGE)
                expect = ("expert", index, part, BASE + offset, n)
                offset += n
                part += 1
                if offset == cut:
                    ready.append(end)
                    if len(ready) < len(SIZES):
                        cut += SIZES[len(ready)]
                    part = 0
            elif background < bg:
                expect = ("background", background // stride, 0, BG_OFFSET + background % BURST, stride)
                background += stride
            else:
                raise ValueError("PI before release or after the end")
            if tuple(r[k] for k in ("kind", "index", "part", "offset", "bytes")) != expect:
                raise ValueError("incorrect PI priority, address or page split")
            pi.append(dict(kind=r["kind"], index=r["index"], part=r["part"],
                           offset=r["offset"], bytes=r["bytes"], start=start, end=end))
    else:
        raise ValueError("missing SD case terminal")
    if (len(published) != JOBS or len(observed) != JOBS or len(ready) != len(SIZES)
            or background != bg or offset != JOBS * JOB_BYTES):
        raise ValueError("incomplete SD or PI sequence")
    if r["disarmed"] != 1 or any(r[k] for k in ("sd_bad", "pi_bad", "errors", "overflow")):
        raise ValueError("guest validation or shutdown failure")
    total = (r["end"] - origin) & MASK
    busy = sum(p["end"] - p["start"] for p in pi)
    if not (last <= total < 2**31 and total == r["total"] and r["issue"] == issued
            and r["polls"] >= head_batches and poll_busy <= r["observe"]
            and issued + r["observe"] + busy <= total):
        raise ValueError("invalid SD case timing or totals")
    return dict(case=name, background_bytes=bg, burst_bytes=stride, origin_count=origin,
                total_count=total, issue_count=issued, observe_count=r["observe"],
                polls=r["polls"], head_batches=head_batches, pi_count=busy,
                other_count=total-issued-r["observe"]-busy, published_ticks=published,
                observed_ticks=observed, band_ready_ticks=ready, transfers=pi)


def verify(lines, *, cadence=False):
    rows = iter(lines)
    if next(rows, "") != BOOT:
        raise ValueError("wrong SD overlap image")
    if cadence and next(rows, "") != CADENCE_PLAN:
        raise ValueError("wrong background cadence plan")
    if lines[-1] == FALLBACK:
        reason = record(next(rows, ""), "UNSUPPORTED", "reason")["reason"]
        if reason not in REASONS or len(lines) != 3 + int(cadence):
            raise ValueError("unexpected SD overlap fallback")
        return dict(mode="fallback", reason=reason, timing_usable=False)
    f = record(next(rows, ""), "FILE", "lba sectors contiguous block")
    lba = f["lba"]
    if not 0 < lba <= 2**32 - 2448 or (f["sectors"], f["contiguous"], f["block"]) != (2448, 1, 1):
        raise ValueError("invalid SD extent")
    cases, deltas = [], []
    plans = [(2**21, n) for n in INTERVALS] if cadence else [(0, BURST), (2**21, BURST)]
    for bg, stride in plans:
        if cadence and record(next(rows, ""), "CADENCE", "burst")["burst"] != stride:
            raise ValueError("unexpected background cadence")
        group = [trial(rows, name, bg, lba, stride) for name in CASES]
        cases.extend(group)
        full, band = group[::3], group[1:3]
        deltas.append(dict(background_bytes=bg, burst_bytes=stride,
                           full_mean_count=mean(t["total_count"] for t in full),
                           band_mean_count=mean(t["total_count"] for t in band),
                           full_first_count=mean(t["band_ready_ticks"][0] for t in full),
                           band_first_count=mean(t["band_ready_ticks"][0] for t in band)))
    if next(rows, "") != (CADENCE_END if cadence else END) or next(rows, None) is not None:
        raise ValueError("unexpected SD terminal or trailing records")
    return dict(mode="image_c", timing_usable=True, lba=lba, cases=cases, pairs=deltas)
