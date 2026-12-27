"""Offline verifier and guest Count observations for the image C SD experiment.

Each finite run compares two release fences on the same contiguous, read-only
extent. A HEAD event timestamps observation of a batch, never media completion.
"""
from itertools import accumulate
from statistics import mean

from sc64_trace import MASK, fields, uint

BOOT = "SDOV,BOOT,scratch=0x02000000,sd_bytes=1253376,rom_offset=0x00060000,vi=320x128x16"
END = "SDOV,END,mode=image_c,cases=8,errors=0"
CADENCE_END = "SDOV,END,mode=image_c,cases=12,errors=0"
CADENCE_PLAN = "SDOV,CADENCE_PLAN,background=2097152,bursts=16384/32768/65536,guard=16"
EXTENT_PLAN = "SDOV,EXTENT_PLAN,sectors=16/102/68/204,guard=16,poll_us=50"
CONSUMER_PLAN = ("SDOV,CONSUMER_PLAN,background=2097152,bursts=16384/32768,"
                 "guard=16,empty_limit=512")
VOLUME_PLAN = ("SDOV,VOLUME_PLAN,background=0/1048576/1572864,burst=32768,"
               "guard=16,empty_limit=512")
VOLUMES = (0, 1 << 20, 3 << 19)
JOIN_PLAN = "SDOV,JOIN_PLAN,background=2097152,burst=32768,guard=16,empty_limit=512"
JOIN_END = "SDOV,END,mode=image_c,cases=4,errors=0"
JOIN_CASES = ("serial0", "overlap1", "overlap2", "serial3")
CONSUMER_CASES = ("off0", "on1", "on2", "off3")
INTERVALS = (16384, 32768, 65536)
FALLBACK = "SDOV,END,mode=fallback,cases=0,errors=0"
CASES = ("full0", "band1", "band2", "full3")
SIZES = (52224,) * 16 + (34816,) * 12
JOBS, JOB_BYTES, CREDITS = 153, 8192, 63
EXTENTS = {"short": (16,)*153, "natural": (102,)*16 + (68,)*12, "uniform": (204,)*12}
WINDOW = "SDOV,WINDOW,offset=2448,sectors=2448"
WINDOW_END = "SDOV,END,mode=image_c,cases=20,errors=0"
RSP_PLAN = ("SDOV,RSP_PLAN,extent=hybrid,background=0,rows=64,bands=28,gate=8,up=8,down=12,"
            "gate_up_calls=24,down_calls=16,pi_chunks=37,mode=polling")
RSP_RAW = "SDOV,RSP_RAW,dots=1536,errors=0"
RSP_SMOKE = "SDOV,RSP_SMOKE,bands=28,logits=1792,errors=0"
LOOK_PLAN = ("SDOV,RSP_LOOK_PLAN,arms=serial0/look1/look2/serial3,"
             "release=band,depth=1,chunk=file_first")
LOOK_CASES = ("serial0", "look1", "look2", "serial3")
WATCH_PLAN = "SDOV,WATCH_PLAN,control=0x09,vi_target=178,record=0101/1010"
SCAN_PLAN = "SDOV,SCAN_PLAN,head=all,capacity=2048,added_reads=0"
WINDOW_SCAN = SCAN_PLAN.replace("added_reads=0", "added_reads=window")
QUIET_AT, SINGLE_AT, DENSE_AT, STOP_AT = 2450000, 2597300, 2588000, 2597800
RETIRE_PLAN = (f"SDOV,RETIRE_PLAN,quiet={QUIET_AT},single={SINGLE_AT},"
               f"dense={DENSE_AT},stop={STOP_AT},blocks=2")
RETIRE_END = "SDOV,END,mode=image_c,cases=16,errors=0"
LIVE_CASES = ("base0", "live1", "live2", "base3")
LIVE_LOOK_PLAN = ("SDOV,RSP_LOOK_PLAN,arms=base0/live1/live2/base3,"
                  "release=band,depth=1,chunk=file_first")
LIVE_PLAN = "SDOV,RSP_REDUCER_PLAN,base=stack_be_bytes,live=register_be_lhu,lookahead=all"
LIVE_SMOKE = "SDOV,RSP_LIVE_SMOKE,bands=28,logits=1792,scales=65536,errors=0"
RESIDENT_PLAN = ("SDOV,RSP_RESIDENT_PLAN,reduce=stack,activation=0/512/1024,"
                 "codes=1536,sums=3584,bytes=1536")
RESIDENT_SMOKE = ("SDOV,RSP_RESIDENT_SMOKE,bands=28,logits=1792,calls=576,reset_calls=8,"
                  "base_bad=0,resident_bad=0,reset_bad=0")
PAIRED = {"live": LIVE_CASES, "resident": ("base0", "resident1", "resident2", "base3")}
PAIRED["cache"] = ("alias0", "clear1", "clear2", "alias3")
# Mode-specific addresses of the linked cache control. The two live copies
# are byte-identical. A relink requires re-evaluating their helper collisions.
CACHE_ENTRIES = {"alias": 0x8003ef60, "clear": 0x80035000}
CACHE_PLAN = ("SDOV,RSP_CACHE_PLAN,alias=0x8003ef60,clear=0x80035000,stack=0x80014320,"
              "load=0x8002b0a0,read=0x8002b2c0,launch=0x8002b3a0,wait=0x8002c0c0")
CACHE_SMOKE = "SDOV,RSP_CACHE_SMOKE,bands=28,logits=1792,stack_bad=0,alias_bad=0,clear_bad=0"
WINDOW_EXTENTS = {**EXTENTS, "hybrid": (102,) + (256,)*8 + (230, 68),
                  "compact": (144,) + (256,)*9}
SHORT_ENDS = tuple(range(0, JOBS*JOB_BYTES + 1, JOB_BYTES))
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
    return {k: v if k in ("case", "kind", "reason", "role", "id", "policy", "bundle", "input", "result", "mode") else uint(v, 32)
            for k, v in data.items()}


def calibration(rows):
    bands = []
    offset = 0
    for i, size in enumerate(SIZES):
        r = record(next(rows, ""), "CONSUMER_CAL", "band offset bytes lo hi sum ok")
        ticks = (r["hi"] - r["lo"]) & MASK
        if ((r["band"], r["offset"], r["bytes"], r["ok"]) != (i, offset, size, 1)
                or not 0 < ticks < 2**31):
            raise ValueError("invalid consumer calibration")
        bands.append(dict(band=i, offset=offset, bytes=size, count=ticks, sum=r["sum"]))
        offset += size
    return bands


def _consume(r, origin, cal, i):
    start, scan, end = ((r[k]-origin) & MASK for k in ("lo", "scan", "hi"))
    if (r["ok"] != 1 or not start <= scan < end < 2**31 or
            any(r[k] != cal[i][k] for k in ("band", "offset", "bytes", "sum"))
            or r["expected"] != r["sum"]):
        raise ValueError("incorrect band checksum or order")
    return dict(band=i, start=start, scan=scan, end=end, count=end-start,
                invalidate_count=scan-start, scan_count=end-scan)


def _lookahead(rows, name, origin, current, offset, n, earliest, *, during=False, relative=False, part=0):
    """Match the one immediately eligible prefix to the consumer it encloses."""
    pi = record(next(rows, ""), "PI", "case bg kind index part offset bytes start end")
    step = record(next(rows, ""), "RSP_LOOK",
                  "case from to offset bytes launch_lo len launch_hi join_lo join_hi status ok")
    i = current["band"]
    wire = offset if relative else BASE+offset
    if (pi != dict(case=name, bg=0, kind="expert", index=i+1, part=part, offset=wire,
                   bytes=n, start=step["len"], end=step["join_hi"]) or
            (step["case"], step["from"], step["to"], step["offset"], step["bytes"]) !=
            (name, i, i+1, wire, n) or step["status"] & 7 or step["ok"] != 1):
        raise ValueError("lookahead identity, status or page cut mismatch")
    lo, issued, hi, wait, end = ((step[k]-origin) & MASK for k in
                                 ("launch_lo", "len", "launch_hi", "join_lo", "join_hi"))
    limit = current["end"] if during else current["start"]
    if not (earliest <= lo <= issued <= hi <= limit and current["end"] <= wait <= end < 2**31
            and (not during or current["start"] <= lo)):
        raise ValueError("PI lookahead launch or join outside its consumer window")
    return dict(kind="expert", index=i+1, part=part, offset=BASE+offset, bytes=n,
                start=issued, end=end, launch_lo=lo, launch_hi=hi, join_lo=wait,
                status=step["status"], nested_band=i)


def trial(rows, name, bg, lba, stride=BURST, *, cal=None, join=False, ends=SHORT_ENDS,
          rsp=False, look=False, watch=False, all_look=False):
    jobs = len(ends) - 1
    profiled = cal is not None
    enabled = rsp or join or profiled and name.startswith("on")
    overlap = join and name.startswith("overlap")
    if join:
        arm = record(next(rows, ""), "JOIN_ARM", "case bg overlap")
        if arm != dict(case=name, bg=bg, overlap=int(overlap)):
            raise ValueError("wrong PI join arm")
    elif profiled:
        arm = record(next(rows, ""), "CONSUMER_ARM", "case bg enabled")
        if arm != dict(case=name, bg=bg, enabled=int(enabled)):
            raise ValueError("wrong consumer arm")
    header = record(next(rows, ""), "CASE", "case bg lba start")
    if (header["case"], header["bg"], header["lba"]) != (name, bg, lba):
        raise ValueError("changed extent or incorrect case order")
    origin = header["start"]
    observed, published, ready, pi = [], [], [], []
    head_lo = []
    polls, cpu, idle = [], [], []
    joins, need_poll = [], False
    prefetch = look and (name.startswith("look") or all_look)
    prefixes = []
    issued = poll_busy = head_batches = last = background = part = offset = 0
    cut = SIZES[0]
    extra = {"PUB": "first jobs lo hi", "HEAD": "first jobs lo hi head",
             "PI": "kind index part offset bytes start end",
             "CASE_END": "end issue observe total polls sd_bad pi_bad disarmed overflow errors"}
    if profiled:
        extra["PI"] += " lo hi status ok"
        extra["HEAD"] += " sent status ok"
        extra["CONSUME"] = "band offset bytes lo scan hi sum expected ok"
        extra["IDLE"] = "lo hi"
        extra["CASE_END"] += " checksum_bad empty empty_omitted empty_omitted_count"
    if join:
        extra["JOIN"] = "index band offset bytes lo start launched wait end hi status ok"
    if rsp:
        extra["RSP"] = "band role offset bytes calls lo hi winner bad"
        extra["CASE_END"] += " rsp_bad"
    for line in rows:
        tag = line.split(",", 2)[1] if line.startswith("SDOV,") else ""
        if tag not in extra:
            raise ValueError("unexpected SD overlap event")
        r = record(line, tag, "case bg " + extra[tag])
        if (r["case"], r["bg"]) != (name, bg):
            raise ValueError("interleaved SD overlap cases")
        if need_poll and tag != "HEAD":
            raise ValueError("expected a poll after the transfer")
        need_poll = False
        if tag == "CASE_END":
            break
        lo, hi = ("start", "end") if tag in ("PI", "JOIN") else ("lo", "hi")
        start, end = ((r[k] - origin) & MASK for k in (lo, hi))
        outer_start, outer_end = start, end
        if profiled and tag in ("PI", "JOIN"):
            outer_start, outer_end = ((r[k]-origin) & MASK for k in ("lo", "hi"))
            if r["ok"] != 1 or r["status"] & 7:
                raise ValueError("busy or failed payload read")
        if not last <= outer_start <= start < end <= outer_end < 2**31:
            raise ValueError("unordered or invalid guest interval")
        previous, last = last, outer_end
        sent, seen = len(published), len(observed)
        room = min(CREDITS - (sent - seen), jobs - sent)
        pending = enabled and len(cpu) < len(ready)
        if pending and tag != "HEAD":
            expected = "RSP" if rsp else "JOIN" if join and background < bg else "CONSUME"
            if tag != expected:
                raise ValueError("missing consumption before next dispatch")
        if join and tag in ("PI", "JOIN") and seen < sent:
            need_poll = True
        if tag == "PUB":
            if not room or (r["first"], r["jobs"]) != (sent, room):
                raise ValueError("wrong publication or ring overrun")
            published.extend([end] * room)
            issued += end - start
        elif tag == "HEAD":
            n = r["jobs"]
            if (r["first"] != seen or not int(not profiled) <= n <= sent - seen or
                    r["head"] != (seen + n) % 64):
                raise ValueError("invalid observed progress")
            if profiled:
                status = r["status"]
                if (r["ok"] != 1 or r["sent"] != sent or sent == seen or status >> 30 != 2
                        or status & 63 != sent % 64 or (status >> 16) & 63 != r["head"]):
                    raise ValueError("poll status disagrees with list progress")
                polls.append(dict(start=start, end=end, first=seen, jobs=n, sent=sent, status=status))
            observed.extend([end] * n)
            if watch:
                head_lo.extend([start] * n)
            poll_busy += end - start
            head_batches += bool(n)
        elif tag == "IDLE":
            if room or background < bg or ends[seen] >= cut:
                raise ValueError("idle despite eligible work")
            idle.append(dict(start=start, end=end))
        elif tag == "RSP":
            i = len(cpu)
            role = "gate" if i < 8 else "up" if i < 16 else "down"
            if (not pending or (r["band"], r["role"], r["offset"], r["bytes"], r["calls"]) !=
                    (i, role, offset - SIZES[i], SIZES[i], 24 if i < 16 else 16)
                    or r["winner"] >= 64 or r["bad"]):
                raise ValueError("incorrect RSP work or numerical disagreement")
            cpu.append(dict(band=i, role=role, start=start, end=end, count=end-start,
                            calls=r["calls"], bytes=r["bytes"], winner=r["winner"]))
            # The next descriptor must have been observed before this consumer.
            # Lookahead does not permit reading an unreleased page prefix.
            if prefetch and i+1 < len(SIZES) and ends[seen] >= cut:
                n = min(cut-offset, BURST, PAGE-(BASE+offset) % PAGE)
                step = _lookahead(rows, name, origin, cpu[-1], offset, n, previous)
                prefixes.append(step)
                pi.append(step)
                last = step["end"]
                offset += n
                part = 1
                if offset == cut:
                    ready.append(last)
                    if len(ready) < len(SIZES):
                        cut += SIZES[len(ready)]
                    part = 0
        elif tag == "CONSUME":
            i = len(cpu)
            if not pending:
                raise ValueError("unexpected consumption")
            cpu.append(_consume(r, origin, cal, i))
        elif tag == "JOIN":
            # JOIN reports the PI observation bracket. Its checksum is nested
            # only in the overlap arm. No second cart operation is legal here.
            i = len(cpu)
            launched, wait = ((r[k] - origin) & MASK for k in ("launched", "wait"))
            if (not pending or background >= bg or not start < launched <= wait <= end or
                    (r["index"], r["band"], r["offset"], r["bytes"]) !=
                    (background//stride, i, BG_OFFSET+background % BURST, stride)):
                raise ValueError("invalid joined background transfer")
            row = record(next(rows, ""), "CONSUME", "case bg " + extra["CONSUME"])
            if (row["case"], row["bg"]) != (name, bg):
                raise ValueError("interleaved joined checksum")
            work = _consume(row, origin, cal, i)
            if overlap:
                if not launched <= work["start"] < work["end"] <= wait:
                    raise ValueError("checksum outside overlap window")
            elif work["start"] < outer_end:
                raise ValueError("serial checksum before PI acknowledgement")
            cpu.append(work)
            last = max(outer_end, work["end"])
            joins.append(dict(band=i, start=start, launched=launched, wait=wait,
                              end=end, span=end-start, wait_count=end-wait,
                              wall=last-outer_start, status=r["status"]))
            pi.append(dict(kind="background", index=r["index"], part=0, offset=r["offset"],
                           bytes=stride, start=start, end=end, lo=outer_start, hi=outer_end,
                           status=r["status"], joined_band=i))
            background += stride
        else:
            if room:
                raise ValueError("PI before pending refill")
            allow = seen == jobs if name.startswith("full") else ends[seen] >= cut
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
            if profiled:
                pi[-1].update(lo=outer_start, hi=outer_end, status=r["status"])
    else:
        raise ValueError("missing SD case terminal")
    if (len(published) != jobs or len(observed) != jobs or len(ready) != len(SIZES)
            or background != bg or offset != ends[-1] or offset != JOBS * JOB_BYTES):
        raise ValueError("incomplete SD or PI sequence")
    if r["disarmed"] != 1 or any(r[k] for k in ("sd_bad", "pi_bad", "errors", "overflow")):
        raise ValueError("guest validation or shutdown failure")
    total = (r["end"] - origin) & MASK
    # In joined arms completion is first observed at the wait. Subtract the
    # nested CPU span exactly once for an exclusive host accounting partition.
    nested = sum(cpu[j["band"]]["count"] for j in joins) if overlap else 0
    nested += sum(cpu[p["nested_band"]]["count"] for p in prefixes)
    busy = sum(p["end"] - p["start"] for p in pi) - nested
    if not (last <= total < 2**31 and total == r["total"] and r["issue"] == issued
            and r["polls"] >= head_batches and poll_busy <= r["observe"]
            and issued + r["observe"] + busy <= total):
        raise ValueError("invalid SD case timing or totals")
    detail = {}
    if rsp:
        # SP input, launch, polling, scale conversion and reduction are all
        # inside this guest interval. Carried PI excludes the nested consumer.
        occupied = sum(t["count"] for t in cpu)
        remainder = total - issued - r["observe"] - busy - occupied
        if (r["rsp_bad"] or len(cpu) != len(SIZES) or cpu[-1]["end"] != total
                or remainder < 0):
            raise ValueError("RSP result, final endpoint or occupancy mismatch")
        detail = dict(consumer_spans=cpu, consumer_count=occupied,
                      first_consumed=cpu[0]["end"], unmarked_count=remainder,
                      tail_count=total-observed[-1],
                      **{role+"_count": sum(t["count"] for t in cpu if t["role"] == role)
                         for role in ("gate", "up", "down")})
        if look:
            if watch:
                detail["observed_lo_ticks"] = head_lo
            setup = sum(p["start"]-p["launch_lo"] for p in prefixes)
            if setup > remainder:
                raise ValueError("lookahead setup double-counted")
            detail.update(look_count=len(prefixes), look_bytes=sum(p["bytes"] for p in prefixes),
                          nested_count=nested, look_setup_count=setup, unmarked_count=remainder-setup,
                          look_join_count=sum(p["end"]-p["join_lo"] for p in prefixes),
                          look_exposed_count=sum(p["end"]-p["launch_lo"] for p in prefixes)-nested)
    if profiled:
        omitted = r["empty_omitted"]
        if (r["checksum_bad"] or len(cpu) != len(SIZES) * enabled
                or r["empty"] + head_batches != r["polls"] or omitted + len(polls) != r["polls"]
                or omitted != max(0, r["empty"] - 512)
                or bool(omitted) != bool(r["empty_omitted_count"])
                or poll_busy + r["empty_omitted_count"] != r["observe"]):
            raise ValueError("inconsistent consumer or poll totals")
        pre = sum(t["start"] - t["lo"] for t in pi)
        post = sum(t["hi"] - t["end"] for t in pi)
        cpu_time = sum(t["count"] for t in cpu)
        idle_time = sum(t["end"] - t["start"] for t in idle)
        remainder = total-issued-r["observe"]-busy-pre-post-cpu_time-idle_time
        if remainder < 0:
            raise ValueError("overlapping consumer and controller costs")
        detail = dict(consumer=enabled, consumer_spans=cpu, consumer_count=cpu_time,
                      invalidate_count=sum(t["invalidate_count"] for t in cpu),
                      poll_spans=polls, empty_polls=r["empty"], empty_omitted=omitted,
                      empty_omitted_count=r["empty_omitted_count"], idle_spans=idle,
                      marked_idle_count=idle_time, pi_setup_count=pre, pi_ack_count=post,
                      unmarked_count=remainder)
        if join:
            if omitted:
                raise ValueError("incomplete joined poll trace")
            detail.update(overlap=overlap, joins=joins, nested_count=nested,
                          joined_wait_count=sum(j["wait_count"] for j in joins),
                          joined_wall_count=sum(j["wall"] for j in joins))
    return dict(case=name, background_bytes=bg, burst_bytes=stride, origin_count=origin,
                total_count=total, issue_count=issued, observe_count=r["observe"],
                polls=r["polls"], head_batches=head_batches, pi_count=busy,
                other_count=total-issued-r["observe"]-busy, published_ticks=published,
                observed_ticks=observed, band_ready_ticks=ready, transfers=pi, **detail)


def _resident_setup(c, row, arm):
    """The timed case excludes IMEM selection and the one-time activation preload."""
    enabled = arm == "resident"
    begin, loaded, end = (row[k] for k in ("setup_start", "load_done", "setup_end"))
    load, upload, until = ((t-begin) & MASK for t in (loaded, end, c["origin_count"]))
    if (row["case"] != c["case"] or row["id"] != arm or
            row["activation_bytes"] != (1536 if enabled else 0) or
            not 0 < load <= upload <= until < 2**31 or (end != loaded) != enabled):
        raise ValueError("invalid RSP setup sequence or preload size")
    c.update(setup=row, kernel_count=load, activation_count=upload-load,
             setup_count=upload, with_setup_count=c["total_count"]+upload,
             sp_activation_bytes=1536 if enabled else 576*512,
             sp_activation_requests=1 if enabled else 576)


def _extent_trials(rows, lba, window, *, rsp=False, look=False, watch=None, paired=None, retire=False):
    """HEAD releases complete descriptors. A band can finish inside a descriptor."""
    cases, summary, source = [], {}, None
    plans = WINDOW_EXTENTS if window else EXTENTS
    if rsp:
        plans = {"hybrid": WINDOW_EXTENTS["hybrid"]}
    for kind, sectors in plans.items():
        if record(next(rows, ""), "EXTENT", "kind jobs") != dict(kind=kind, jobs=len(sectors)):
            raise ValueError("incorrect SD extent geometry")
        ends = tuple(accumulate((n * 512 for n in sectors), initial=0))
        group = []
        names = PAIRED[paired] if paired else LOOK_CASES if look else CASES
        a, b = ("base", paired) if paired else ("serial", "look") if look else ("full", "band")
        if paired == "cache":
            a, b = "alias", "clear"
        for i, name in enumerate(names * (4 if retire else 2 if watch else 1)):
            p = record(next(rows, ""), "PREFILL", "case source_lba sectors chunk tail reads bad ok")
            if source is None:
                source = p["source_lba"]
            if (not lba <= source <= lba + 2448 - 128 or (source-lba) % 128 == 0
                    or p != dict(case=name, source_lba=source, sectors=2448, chunk=128,
                                 tail=16, reads=20, bad=0, ok=1)):
                raise ValueError("unverified, changed or self-matching scratch prefill")
            arm = b if i % 4 in (1, 2) else a
            if paired == "cache":
                row = record(next(rows, ""), "RSP_CACHE", "case id entry")
                if row != dict(case=name, id=arm, entry=CACHE_ENTRIES[arm]):
                    raise ValueError("unexpected linked reducer placement")
            if paired == "live":
                if next(rows, "") != f"SDOV,RSP_REDUCER,case={name},id={arm}":
                    raise ValueError("unexpected reducer assignment")
            if paired == "resident":
                setup = record(next(rows, ""), "RSP_RESIDENT",
                               "case id setup_start load_done setup_end activation_bytes")
            c = trial(rows, name, 0, lba, ends=ends, rsp=rsp, look=look, watch=bool(watch),
                      all_look=bool(paired))
            c.update(geometry=kind, first_pi=c["transfers"][0]["start"],
                     first_ready=c["band_ready_ticks"][0], last_head=c["observed_ticks"][-1],
                     first_head=c["observed_ticks"][0], first_pub=c["published_ticks"][0])
            if watch:
                watch(rows, c, i)
            if paired:
                c["launch_ids"] = [t["index"] for t in c["transfers"] if "nested_band" in t]
            if paired == "cache":
                c.update(reducer=arm, entry=CACHE_ENTRIES[arm])
            if paired == "live":
                c["reducer"] = arm
            if paired == "resident":
                _resident_setup(c, setup, arm)
            group.append(c)
        cases.extend(group)
        fields = ("first_pub", "first_head", "first_pi", "first_ready", "last_head",
                  "issue_count", "observe_count", "pi_count", "total_count", "polls", "head_batches")
        if rsp:
            fields += ("consumer_count", "gate_count", "up_count", "down_count",
                       "first_consumed", "tail_count", "unmarked_count")
            if len({tuple(t["winner"] for t in c["consumer_spans"]) for c in group}) != 1:
                raise ValueError("RSP local winners changed between matched passes")
        if look:
            fields += ("look_count", "look_bytes", "nested_count", "look_setup_count",
                       "look_join_count", "look_exposed_count")
        if paired == "resident":
            fields += ("kernel_count", "activation_count", "setup_count", "with_setup_count",
                       "sp_activation_bytes", "sp_activation_requests")
        summary[kind] = {"sectors": sectors}
        for policy, arm in ((a, group[::4]+group[3::4]), (b, group[1::4]+group[2::4])):
            summary[kind][policy] = {key: mean(c[key] for c in arm) for key in fields}
        summary[kind]["saved"] = summary[kind][a]["total_count"] - summary[kind][b]["total_count"]
    terminal = RETIRE_END if retire else END if watch else JOIN_END if rsp else WINDOW_END if window else CADENCE_END
    if next(rows, "") != terminal or next(rows, None) is not None:
        raise ValueError("unexpected extent terminal or trailing records")
    return dict(mode="image_c", timing_usable=True, lba=lba, prefill_lba=source,
                cases=cases, summary=summary, **({"file_sector": 2448} if window else {}))


def verify(lines, *, cadence=False, consumer=False, volume=False, join=False, extent=False,
           window=False, rsp=False, look=False, watch=None, paired=None, scan=False, retire=False):
    look = look or bool(watch) or bool(paired)
    rsp = rsp or look
    window = window or rsp
    extent = extent or window
    consumer = consumer or volume or join
    rows = iter(lines)
    if next(rows, "") != BOOT:
        raise ValueError("wrong SD overlap image")
    if cadence and next(rows, "") != CADENCE_PLAN:
        raise ValueError("wrong background cadence plan")
    if extent and next(rows, "") != EXTENT_PLAN:
        raise ValueError("wrong SD extent plan")
    if window and next(rows, "") != WINDOW:
        raise ValueError("wrong file window")
    if rsp and next(rows, "") != RSP_PLAN:
        raise ValueError("wrong RSP expert plan")
    look_plan = LOOK_PLAN
    if paired:
        look_plan = f"SDOV,RSP_LOOK_PLAN,arms={'/'.join(PAIRED[paired])},release=band,depth=1,chunk=file_first"
    if look and next(rows, "") != look_plan:
        raise ValueError("wrong RSP prefetch policy")
    if paired and next(rows, "") != {"live": LIVE_PLAN, "resident": RESIDENT_PLAN, "cache": CACHE_PLAN}[paired]:
        raise ValueError("wrong matched RSP plan")
    if watch and next(rows, "") != WATCH_PLAN:
        raise ValueError("wrong SD recorder plan")
    if scan and next(rows, "") != (WINDOW_SCAN if retire else SCAN_PLAN):
        raise ValueError("wrong SD poll retention plan")
    if retire and next(rows, "") != RETIRE_PLAN:
        raise ValueError("wrong terminal poll intervention")
    plan = JOIN_PLAN if join else VOLUME_PLAN if volume else CONSUMER_PLAN
    if consumer and next(rows, "") != plan:
        raise ValueError("wrong consumer plan")
    if lines[-1] == FALLBACK:
        reason = record(next(rows, ""), "UNSUPPORTED", "reason")["reason"]
        smoke = [RSP_RAW]
        if paired == "live":
            smoke.append(LIVE_SMOKE)
        if paired == "resident":
            smoke.extend((RSP_RAW, RESIDENT_SMOKE))
        if paired == "cache":
            smoke.extend((RSP_RAW, RSP_RAW, CACHE_SMOKE))
        if rsp and any(next(rows, "") != line for line in (*smoke, RSP_SMOKE)):
            raise ValueError("missing or failed RSP arithmetic smoke")
        allowed = REASONS | {"recorder_not_idle"} if watch else REASONS
        if reason not in allowed or next(rows, "") != FALLBACK or next(rows, None) is not None:
            raise ValueError("unexpected SD overlap fallback")
        return dict(mode="fallback", reason=reason, timing_usable=False)
    f = record(next(rows, ""), "FILE", "lba sectors contiguous block")
    lba = f["lba"]
    if not 0 < lba <= 2**32 - 2448 or (f["sectors"], f["contiguous"], f["block"]) != (2448, 1, 1):
        raise ValueError("invalid SD extent")
    if extent:
        return _extent_trials(rows, lba, window, rsp=rsp, look=look, watch=watch, paired=paired,
                              retire=retire)
    cases, deltas = [], []
    cal = calibration(rows) if consumer else None
    plans = [(2**21, n) for n in INTERVALS] if cadence else [(0, BURST), (2**21, BURST)]
    if join:
        plans = [(2**21, 32768)]
    elif volume:
        plans = [(n, 32768) for n in VOLUMES]
    elif consumer:
        plans = [(2**21, n) for n in INTERVALS[:2]]
    for bg, stride in plans:
        if volume:
            if record(next(rows, ""), "VOLUME", "bg burst") != dict(bg=bg, burst=stride):
                raise ValueError("unexpected background volume")
        elif not join and (cadence or consumer) and record(next(rows, ""), "CADENCE", "burst")["burst"] != stride:
            raise ValueError("unexpected background cadence")
        names = JOIN_CASES if join else CONSUMER_CASES if consumer else CASES
        group = [trial(rows, name, bg, lba, stride, cal=cal, join=join) for name in names]
        cases.extend(group)
        if consumer:
            off, on = group[::3], group[1:3]
            delta = dict(background_bytes=bg, burst_bytes=stride)
            for key in ("total_count", "polls", "empty_polls", "issue_count", "observe_count",
                        "pi_count", "pi_setup_count", "pi_ack_count", "consumer_count",
                        "invalidate_count", "marked_idle_count", "unmarked_count"):
                delta[key] = mean(c[key] for c in on) - mean(c[key] for c in off)
            delta["first_ready"] = (mean(c["band_ready_ticks"][0] for c in on)
                                    - mean(c["band_ready_ticks"][0] for c in off))
            deltas.append(delta)
            continue
        full, band = group[::3], group[1:3]
        deltas.append(dict(background_bytes=bg, burst_bytes=stride,
                           full_mean_count=mean(t["total_count"] for t in full),
                           band_mean_count=mean(t["total_count"] for t in band),
                           full_first_count=mean(t["band_ready_ticks"][0] for t in full),
                           band_first_count=mean(t["band_ready_ticks"][0] for t in band)))
    terminal = JOIN_END if join else CADENCE_END if cadence or volume else END
    if next(rows, "") != terminal or next(rows, None) is not None:
        raise ValueError("unexpected SD terminal or trailing records")
    if join:
        return dict(mode="image_c", timing_usable=True, lba=lba, cases=cases, calibration=cal,
                    overlap_minus_serial=deltas[0])
    if consumer:
        return dict(mode="image_c", timing_usable=True, lba=lba, cases=cases, calibration=cal,
                    on_minus_off=deltas)
    return dict(mode="image_c", timing_usable=True, lba=lba, cases=cases, pairs=deltas)
