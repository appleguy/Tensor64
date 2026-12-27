"""Eight-request image C study. Guest release is always the observed HEAD.

Use raw marker intersections only for cross-domain endpoints and enumerate
ordered Type 5 pulses only if both engines supply all eight closed pairs.
"""
from collections import deque
from statistics import mean, median

import q8_sd_engine as engine
import q8_sd_duo as duo
import q8_sd_log as sd
import sc64_trace as trace

PLAN = "SDOV,STREAM_PLAN,jobs=8,sectors=16,control=0x09,vi_target=178,polls=4/50,gap_us=50"
PACE_PLAN = "SDOV,PACE_PLAN,jobs=8,sectors=16,control=0x09,vi_target=178,poll_us=4,gaps=queued/0/20/80"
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


def _watch_profile(cap, origin, case):
    """Bound visible activity independently of completion and guest observation."""
    raw = engine._levels(cap)
    if raw["problems"]:
        return raw
    left, right = [e.ns for e in cap.events if e.kind == 4 and e.value]
    states = raw["states_ns"]
    if (raw["error_seen"] or any(v and not left <= t <= right for t, v in states)
            or any(raw[key]["open_ns"] is not None for key in ("dma", "dat", "clock_stop"))):
        raw["problems"].append("open, out-of-window or failed SD activity")
        return raw

    dma, dat = (raw[key]["pulses_ns"] for key in ("dma", "dat"))
    try:
        a, b = cap.alignment(origin)
    except ValueError as exc:
        raw["problems"].append(str(exc))
        return raw
    raw.update(origin_count=origin, offset_ns=(a, b))
    if not dma or not dat:
        raw["problems"].append("missing engine levels")
        return raw

    # Retain the final observed edges even if adjacent pulses coalesced.
    # An unassigned edge is not sufficient to infer a per-descriptor price.
    raw["final_visible_ns"] = max(dma[-1][1], dat[-1][1])
    count = len(case["observed_ticks"])
    if (len(dma) != count or len(dat) != count or
            any(max(d, t) >= min(e, u) for (d, e), (t, u) in zip(dma, dat)) or
            any(max(dma[i-1][1], dat[i-1][1]) > min(dma[i][0], dat[i][0])
                for i in range(1, count))):
        raw["problems"].append("ambiguous job boundaries")
        return raw
    jobs = []
    last = None
    for i, ((d0, d1), (t0, t1)) in enumerate(zip(dma, dat)):
        start, finish = min(d0, t0), max(d1, t1)
        # Extend the Count read by its final quantized bin and the FPGA edge by
        # a recorder tick. Keep both ends of the clock intersection throughout.
        edge = ((finish+a-cap.tick_ns)*3/64, (finish+b+cap.tick_ns)*3/64)
        lo, hi = case["observed_lo_ticks"][i], case["observed_ticks"][i]
        if edge[0] > hi+1:
            raw["problems"].append("observed release precedes raw activity")
            return raw
        jobs.append(dict(job=i, dat_ns=t1-t0, dma_ns=d1-d0,
                         gap_ns=start-last if last is not None else None,
                         endpoint_count=edge, observed_count=hi, poll_lo_count=lo,
                         observation_tail_count=(hi-edge[1], hi+1-edge[0])))
        last = finish
    raw["jobs"] = jobs
    return raw


def _scan(rows, case):
    """Cross-check every status load against the independent advancement log."""
    origin = case["origin_count"]
    last = case["published_ticks"][-1]
    size = len(case["observed_ticks"])
    count = case["polls"]
    if not 1 <= count <= 2048:
        raise ValueError("bad number of recorded polls")
    head = occupied = 0
    polls, brackets = [], []
    busy = [(t["start"], t["end"]) for t in case["consumer_spans"]]
    busy += [(t.get("launch_lo", t["start"]), t["end"]) for t in case["transfers"]]
    for n in range(count):
        p = sd.record(next(rows, ""), "POLL", "case index lo hi status")
        lo, hi = ((p[k]-origin) & MASK for k in ("lo", "hi"))
        status = p["status"]
        new = status >> 16 & 63
        if (p["case"] != case["case"] or n != p["index"] or
                not last <= lo < hi <= case["total_count"] or
                status >> 30 != 2 or status & 63 != size or not head <= new <= size or
                head == size or any(hi > t and lo < end for t, end in busy)):
            raise ValueError("invalid or overlapping SD status read")
        for j in range(head, new):
            if (case["observed_lo_ticks"][j], case["observed_ticks"][j]) != (lo, hi):
                raise ValueError("poll does not match advancing HEAD")
            brackets.append(dict(before=n-1 if n else None, after=n,
                                 lower=polls[-1]["lo"] if n else last, upper=hi))
        polls.append(dict(lo=lo, hi=hi, head=new, status=status, state=status >> 24 & 15))
        occupied += hi-lo
        last, head = hi, new
    if head != size or occupied != case["observe_count"]:
        raise ValueError("incomplete poll coverage or timing")
    case.update(poll_spans=polls, release_brackets=brackets)


def _quiet_window(case, record, dense):
    """Check that the hold displaced work only at an idle dispatch boundary."""
    if (record["case"] != case["case"] or record["dense"] != dense or
            record["entered"] not in (0, 1)):
        raise ValueError("incorrect terminal probe arm")
    case["probe"] = record
    if not record["entered"]:
        if any(record[k] for k in ("begin", "end", "index", "reads", "before", "after", "pi")):
            raise ValueError("interval recorded for absent intervention")
        return
    begin, end = ((record[k]-case["origin_count"]) & MASK for k in ("begin", "end"))
    index, n = record["index"], record["reads"]
    polls = case["poll_spans"]
    if not (sd.QUIET_AT <= begin <= end <= case["total_count"] and index+n <= len(polls)):
        raise ValueError("terminal probe bounds")
    events = case["consumer_spans"] + case["transfers"]
    before = polls[index-1]["head"] if index else 0
    after = polls[index+n-1]["head"] if n else before
    if ((before, after) != (record["before"], record["after"]) or
            (index and polls[index-1]["hi"] > begin) or
            (index+n < len(polls) and polls[index+n]["lo"] < end) or
            any(t["end"] > begin and t.get("launch_lo", t["start"]) < end for t in events)):
        raise ValueError("probe crossed PI, consume, or a non-window read")
    target = sd.DENSE_AT if dense else sd.SINGLE_AT
    finish = len(case["observed_ticks"])
    expected = before < finish and not (record["pi"] & 7) and begin < target
    if bool(n) != expected or (n and not dense and n != 1):
        raise ValueError("unexpected number of window reads")
    record.update(start_count=begin, end_count=end, hold_count=end-begin)
    if not n:
        return
    sample = polls[index:index+n]
    if (not target <= sample[0]["lo"] < sample[-1]["hi"] <= end or
            (dense and after < finish and end < sd.STOP_AT) or
            (dense and n > 1 and sample[-2]["hi"] >= sd.STOP_AT)):
        raise ValueError("terminal poll window disagrees with plan")
    record.update(first_count=sample[0]["lo"], first_head=sample[0]["head"],
                  poll_count=sum(p["hi"]-p["lo"] for p in sample),
                  reached_by_single=any(p["head"] == finish and p["hi"] <= sd.SINGLE_AT
                                        for p in sample))


def _watch(rows, case, i, *, scan=False, retire=False, gated=False, chain=False, enabled=None):
    name = case["case"]
    if retire:
        probe = sd.record(next(rows, ""), "RETIRE", "case dense entered begin end index reads before after pi")
    extra = " fast_raw fast_ok min_words sampled" if gated else ""
    if chain:
        r = sd.record(next(rows, ""), "CHAIN_WATCH",
                      "case on band head sent pi_status vi_in vi_out arm_lo arm_hi reg stable clear" + extra)
        if (r["band"] or r["sent"] or r["head"] or r["pi_status"] & 7 or r["vi_in"] > 1023):
            raise ValueError("recorder opened after first dispatch or with outstanding PI")
        r["start"] = case["origin_count"]
    else:
        r = sd.record(next(rows, ""), "WATCH", "case on vi_in vi_out start reg stable clear" + extra)
    if gated:
        level = r["fast_raw"] & 31
        if (r["fast_raw"] != 0x5b060000 | level or r["fast_ok"] != 1 or
                r["min_words"] != level or r["sampled"] != int(level != 31)):
            raise ValueError("inconsistent pre-disarm FAST minimum")
        # Reset writes set this field to 31. An unprimed window has no minimum.
        case["fifo_min_halfwords"] = level if r["sampled"] else None
    all_on = ("release" in case or "bridge" in case or
              ("sectors_per_descriptor" in case and "kernel" not in case))
    on = 1 if all_on else (i & 1) ^ ((i >> 2) & 1)
    if enabled is not None:
        on = enabled
    if (r["case"] != name or r["start"] != case["origin_count"] or
            r["on"] != on or r["clear"] != 1 or (not chain and r["vi_in"] >> 1 != 89) or r["vi_out"] > 1023):
        raise ValueError("incorrect recorder arm, phase or origin")
    markers = [next(rows, "") for _ in engine.TAGS]
    x, y = [engine._mark(line, name, tag) for line, tag in zip(markers, engine.TAGS)]
    if chain and not (0 < (r["arm_hi"]-r["arm_lo"]) & MASK <=
                      (x[0]-r["arm_lo"]) & MASK <= (r["start"]-r["arm_lo"]) & MASK < 2**31):
        raise ValueError("chain recorder not armed before the first marker")
    duration = case["total_count"]
    if not ((x[1]-x[0]) & MASK <= (r["start"]-x[0]) & MASK < 2**31 and
            duration <= (y[0]-r["start"]) & MASK <= (y[1]-r["start"]) & MASK < 2**31):
        raise ValueError("markers do not bracket the entire guest run")
    case.update(watch=r, block=i//4, markers=[x, y])
    if not gated:
        case.update(policy="look" if i%4 in (1, 2) else "serial",
                    launch_ids=[t["index"] for t in case["transfers"] if "nested_band" in t])
    if scan:
        _scan(rows, case)
    if retire:
        _quiet_window(case, probe, i >= 8)
    if not on:
        if r["reg"] or r["stable"]:
            raise ValueError("unexpected recorder activity")
        return
    header = next(rows, "")
    n = trace.uint(trace.fields(header.split(",")[2:]).get("events", ""), 13)
    block = deque([header])
    while n:
        line = next(rows, "")
        words = line.split()
        if not line.startswith("TE ") or not 0 < len(words)-1 <= n:
            raise ValueError("incomplete or excessive recorder rows")
        n -= len(words)-1
        block.append(line)
    case["trace"] = engine._trace(block, markers, r, case, _watch_profile, control=0x0b if chain else 0x09)
    if scan and not case["trace"]["problems"]:
        for j, window in zip(case["trace"]["jobs"], case["release_brackets"]):
            a, b = j["endpoint_count"]
            # A read fully beyond the latest possible activity end that still
            # sees the old HEAD establishes a lower bound on release latency.
            j["release_delay_count"] = (max(0, window["lower"]-b), window["upper"]+1-a)
            j["old_head_after_close"] = window["lower"] > b
        if retire and probe["reads"]:
            p = case["poll_spans"][probe["index"]]
            earliest, latest = case["trace"]["jobs"][-1]["endpoint_count"]
            lo = p["lo"]-latest
            hi = p["hi"]+1-earliest
            probe.update(first_after_close=(lo, hi), fixed_in_window=not probe["dense"] and
                         7500 <= lo <= hi <= 8500)


def _contrast(look, serial):
    """Look minus serial, pairing only the enabled passes within one block."""
    def delta(l, s):
        return l[0]-s[1], l[1]-s[0]

    jobs = []
    for l, s in zip(look["trace"]["jobs"], serial["trace"]["jobs"]):
        head = l["observed_count"]-s["observed_count"]
        jobs.append(dict(job=l["job"], head=head,
                         raw_close=delta(l["endpoint_count"], s["endpoint_count"]),
                         tail=delta(l["observation_tail_count"], s["observation_tail_count"]),
                         dat_ns=l["dat_ns"]-s["dat_ns"], dma_ns=l["dma_ns"]-s["dma_ns"],
                         gap_ns=l["gap_ns"]-s["gap_ns"] if jobs else None))
    return dict(block=look["block"], wall=look["total_count"]-serial["total_count"],
                launches=look["launch_ids"], jobs=jobs)


def _recorder_effect(cases):
    effects = {}
    for policy in ("serial", "look"):
        pairs = []
        for name in dict.fromkeys(c["case"] for c in cases if c["policy"] == policy):
            off, on = sorted((c for c in cases if c["case"] == name), key=lambda c: c["watch"]["on"])
            pairs.append(dict(case=name, wall=on["total_count"]-off["total_count"],
                              head=on["last_head"]-off["last_head"],
                              changed_ids=off["launch_ids"] != on["launch_ids"]))
        effects[policy] = dict(wall=mean(p["wall"] for p in pairs),
                               head=mean(p["head"] for p in pairs), pairs=pairs)
    effects["interaction"] = {k: effects["look"][k]-effects["serial"][k] for k in ("wall", "head")}
    return effects


def verify_watch(lines, *, scan=False, retire=False):
    def read_case(rows, case, index):
        _watch(rows, case, index, scan=scan or retire, retire=retire)

    result = sd.verify(lines, watch=read_case, scan=scan or retire, retire=retire)
    if not result["timing_usable"]:
        return result
    cases = result["cases"]
    if retire:
        # These runs contain an intentional hold. Never export their wall
        # difference as a throughput saving.
        result.pop("summary")
        result["throughput_usable"] = False
        result["recorder_effect"] = dict(single=_recorder_effect(cases[:8]),
                                         dense=_recorder_effect(cases[8:]))
    else:
        result["recorder_effect"] = _recorder_effect(cases)
    result["trace_usable"] = all(not c["trace"]["problems"] for c in cases if c["watch"]["on"])
    if result["trace_usable"]:
        contrasts = []
        for i in range(len(cases)//4):
            by_policy = {c["policy"]: c for c in cases if c["watch"]["on"] and c["block"] == i}
            contrasts.append(_contrast(by_policy["look"], by_policy["serial"]))
        result["contrasts"] = contrasts
    return result


def _gated_readback(rows, case, index):
    """Align both windows to Type 5 while preserving every physical poll."""
    polls = case["poll_spans"]
    case["observed_lo_ticks"] = [p["lo"] for p in polls for _ in range(p["first"], p["head"])]
    _watch(rows, case, index, gated=True)
    # B10 retires at global HEAD 21. The last poll before band 50 compute
    # determines whether the guest will carry band 51 across it.
    before = case["consumer_spans"][50]["start"]
    decision = max(i for i, p in enumerate(polls) if p["hi"] <= before)
    new = next(i for i, p in enumerate(polls) if p["head"] >= 21)
    hit = 51 in case["launch_ids"]
    eligible = new <= decision
    if hit != (eligible and case["arm"] != "serial"):
        raise ValueError("band 51 launch disagrees with its last legal HEAD poll")
    case["head21"] = dict(old_read=new-1, new_read=new, decision_read=decision,
                          carried=hit, relative_to_compute=polls[new]["hi"]-before)
    if case["arm"] in ("serial", "look"):
        case["head21"]["eligible"] = eligible
    if not case["watch"]["on"] or case["trace"]["problems"]:
        return
    jobs = case["trace"]["jobs"]
    # Both global job indices and offsets are zero-based, B6 ends at job
    # 16. The second doorbell releases B7 and must follow A's final PI ACK.
    pub = case["publications"][2]
    lo, hi = jobs[16]["endpoint_count"]
    case["handoff"] = dict(b6_end_minus_publication=(lo-pub["end"]-1, hi-pub["start"]),
                           b5_b6_ns=jobs[16]["gap_ns"], b6_b7_ns=jobs[17]["gap_ns"],
                           b7_b8_ns=jobs[18]["gap_ns"])
    lo, hi = jobs[20]["endpoint_count"]
    for key, i in (("old", new-1), ("success", new), ("decision", decision)):
        p = polls[i]
        case["head21"][key+"_minus_raw_count"] = (p["lo"]-hi, p["hi"]+1-lo)


def _chain_readback(rows, case, index):
    case["observed_lo_ticks"] = [p["lo"] for p in case["poll_spans"] for _ in range(p["first"], p["head"])]
    _watch(rows, case, index, gated=True, chain=True)
    if not case["watch"]["on"] or case["trace"]["problems"]:
        return
    jobs = case["trace"]["jobs"]
    if "sectors_per_descriptor" in case:
        # Index by the actual release geometry. The three experiments
        # end at the same sector but have different descriptor ordinals.
        cuts = case["sectors_per_descriptor"]
        for i, job in enumerate(jobs):
            ordinal, local = divmod(i, len(cuts))
            job.update(ordinal=ordinal, first_sector=sum(cuts[:local]), sectors=cuts[local])
        for field, event in (("first", jobs[0]), ("last", jobs[-1])):
            case[field+"_raw_lo"], case[field+"_raw_hi"] = event["endpoint_count"]
            case[field+"_lag_lo"], case[field+"_lag_hi"] = event["observation_tail_count"]
        case["raw_dat_ns"] = sum(j["dat_ns"] for j in jobs)
        case["raw_gap_ns"] = sum(j["gap_ns"] for j in jobs[1:])
        return
    # Keep DMA and DAT on one axis, and preserve the entire clock bound.
    # The trace clock advances every 320 ns, even for multiple changes in a bin.
    for name, job in (("a11_b1", 11), ("b11_c1", 22), ("c11_d1", 33)):
        case[name+"_ns"] = jobs[job]["gap_ns"]
    for name, job in (("b11", 21), ("c1", 22), ("c11", 32), ("d1", 33), ("d11", 43)):
        case[name+"_raw_lo"], case[name+"_raw_hi"] = jobs[job]["endpoint_count"]
    case["d11_tail_lo"], case["d11_tail_hi"] = jobs[43]["observation_tail_count"]


def _rank_readback(rows, case, index):
    """One continuous trace, in early-start Count. Keep demand fields local."""
    early = case["handoff"]
    t = early["timing"]
    visits = []
    for poll in early["polls"]["visits"]:
        visits.extend([(poll["lo"],poll["hi"])]*(poll["head"]-len(visits)))
    if len(visits) != 8:
        raise ValueError("rank recording does not cover eight early jobs")
    base = t["demand_lo"]
    visits.extend((base+p["lo"],base+p["hi"]) for p in case["poll_spans"]
                  for _ in range(p["first"],p["head"]))
    if len(visits) != t["end_head"]:
        raise ValueError("rank recording misses demand observations")
    timeline = dict(case=case["case"], origin_count=early["origin_count"],
                    total_count=t["demand_hi"], observed_ticks=[b for a,b in visits],
                    observed_lo_ticks=[a for a,b in visits])
    on = (index & 1) ^ (index // 10)
    _watch(rows, timeline, index, gated=True, chain=True, enabled=on)
    case.update(watch=timeline["watch"], markers=timeline["markers"],
                block=index//10, fifo_min_halfwords=timeline["fifo_min_halfwords"])
    if not on:
        return
    raw = case["trace"] = timeline["trace"]
    if raw["problems"]:
        return
    if (raw["declared"] >= 2560 or case["watch"]["reg"] & 0x6000 or
            len(raw["jobs"]) != t["end_head"]):
        raw["problems"].append("incomplete or saturated rank recording")
        return
    # All epoch changes are explicit. An advancing HEAD may retire several
    # descriptors in a single read. Raw retirement must follow publication.
    starts = [t["post_lo"]]*8 + [p["post_lo"] for p in early["publications"] for _ in range(p["jobs"])]
    for job,start in zip(raw["jobs"],starts,strict=True):
        if job["endpoint_count"][1] < start:
            raw["problems"].append("rank recording retires an unpublished descriptor")
            break


def verify_rank_watch(lines, handoff):
    result = duo.verify_chain(lines, watch=_rank_readback, handoff=handoff, rank=True)
    if result["timing_usable"]:
        enabled = [c for c in result["cases"] if c["watch"]["on"]]
        result["trace_usable"] = len(enabled)==10 and all(not c["trace"]["problems"] for c in enabled)
    return result


def verify_chain_watch(lines, *, tile=False, partition=False, phase_cuts=False, resident=False, distinct=False):
    phase_cuts = phase_cuts or distinct
    result = duo.verify_chain(lines, watch=_chain_readback, tile=tile, partition=partition,
                              phase_cuts=phase_cuts, resident=resident, distinct=distinct)
    if not result["timing_usable"]:
        return result
    cases = result["cases"]
    enabled = [c for c in cases if c["watch"]["on"]]
    result["trace_usable"] = all(not c["trace"]["problems"] for c in enabled)
    if resident:
        _paired_effect(result, enabled, "tile", "resident", "d_last_head")
        for arm, stats in result["summary"].items():
            for flag, label in enumerate(("off", "on")):
                group = [c for c in cases if c["arm"] == arm and c["watch"]["on"] == flag]
                for k in ("total_count", "consumer_count", "gate_count", "exposed_pi_count",
                          "d_last_head", "tail_count", "look_count", "polls", "with_kernel"):
                    stats[label+"_"+k] = mean(c[k] for c in group)
    if partition or phase_cuts or resident:
        if result["trace_usable"]:
            for arm, stats in result["summary"].items():
                group = [c for c in enabled if c["arm"] == arm]
                for k in ("first_raw_lo", "first_raw_hi", "first_lag_lo", "first_lag_hi",
                          "last_raw_lo", "last_raw_hi", "last_lag_lo", "last_lag_hi",
                          "raw_dat_ns", "raw_gap_ns"):
                    stats[k] = mean(c[k] for c in group)
                stats["max_records"] = max(c["trace"]["declared"] for c in group)
        return result
    control, treatment = ("serial", "tile") if tile else ("pair", "chain")
    _paired_effect(result, enabled, control, treatment, "d_last_head")
    if result["trace_usable"]:
        for arm, stats in result["summary"].items():
            on = [c for c in enabled if c["arm"] == arm]
            for k in ("a11_b1_ns", "b11_c1_ns", "c11_d1_ns", "d11_tail_lo", "d11_tail_hi",
                      *(f"{job}_raw_{side}" for job in ("b11", "c1", "c11", "d1", "d11") for side in ("lo", "hi"))):
                stats[k] = mean(c[k] for c in on)
            stats["max_records"] = max(c["trace"]["declared"] for c in on)
    return result


def verify_gated_watch(lines, *, active=False, release=False, bridge=False, mid=False):
    """Verify paired recorder controls or a fully recorded scheduling study."""
    bridge = bridge or mid
    result = duo.verify(lines, watch=_gated_readback, active=active, release=release, bridge=bridge, mid=mid)
    if not result["timing_usable"]:
        return result
    cases = result["cases"]
    enabled = [c for c in cases if c["watch"]["on"]]
    result["trace_usable"] = all(not c["trace"]["problems"] for c in enabled)
    if release or bridge:
        if result["trace_usable"]:
            for arm in result["summary"]:
                group = [c for c in cases if c["arm"] == arm]
                if bridge:
                    ends = [c["trace"]["jobs"][12]["endpoint_count"] for c in group]
                    result["summary"][arm].update(b2_raw_lo=mean(a for a, _ in ends),
                                                  b2_raw_hi=mean(b for _, b in ends))
                if mid:
                    for c in group:
                        lo, hi = c["trace"]["jobs"][14]["endpoint_count"]
                        start = c["consumer_spans"][33]["start"]
                        c["b4_raw_at_33"] = [lo-start, hi-start]
                    result["summary"][arm].update(
                        b4_raw_at_33_lo=mean(c["b4_raw_at_33"][0] for c in group),
                        b4_raw_at_33_hi=mean(c["b4_raw_at_33"][1] for c in group),
                        carried_39=sum(39 in c["launch_ids"] for c in group))
                result["summary"][arm].update(
                    b6_b7_ns=mean(c["handoff"]["b6_b7_ns"] for c in group),
                    tail_published=mean(c["publications"][2]["end"] for c in group),
                    b7_dat_ns=mean(c["trace"]["jobs"][17]["dat_ns"] for c in group))
        return result
    control, treatment = ("serial", "look") if active else ("base", "gated")
    _paired_effect(result, enabled, control, treatment, "b_last_head")
    return result


def _paired_effect(result, enabled, control, treatment, head_key):
    cases = result["cases"]
    pairs = []
    for first, second in zip(cases[:4], cases[4:]):
        off, on = sorted((first, second), key=lambda c: c["watch"]["on"])
        pairs.append(dict(arm=first["arm"], off=off["case"], on=on["case"],
                          wall=on["total_count"]-off["total_count"],
                          head=on[head_key]-off[head_key],
                          changed_ids=on["launch_ids"] != off["launch_ids"]))
    effect = {}
    for arm in (control, treatment):
        group = [p for p in pairs if p["arm"] == arm]
        effect[arm] = dict(wall=mean(p["wall"] for p in group),
                           head=mean(p["head"] for p in group), pairs=group)
    effect["interaction"] = {k: effect[treatment][k]-effect[control][k] for k in ("wall", "head")}
    result["recorder_effect"] = effect
    if result["trace_usable"]:
        result["contrasts"] = []
        for block in (0, 1):
            arms = {c["arm"]: c for c in enabled if c["block"] == block}
            result["contrasts"].append(_contrast(arms[treatment], arms[control]))
    return result


def _treatment(n, pace=False):
    block, pos = divmod(n, 4)
    arm = ((0, 1, 3, 2)[pos if n < 16 else 3-pos] + block) % 4
    if pace:
        return {"case": f"s{n:02d}", "pass": block % 4, "paced": int(arm != 0),
                "adjacent": 0, "poll_us": 4, "on": int(block % 4 in (1, 2)),
                "delay_us": (0, 0, 20, 80)[arm]}
    return {"case": f"s{n:02d}", "pass": block % 4, "paced": arm & 1,
            "adjacent": arm >> 1, "poll_us": 4 if n < 16 else 50,
            "on": int(block % 4 in (1, 2))}


def _case(rows, n, pace=False):
    r = sd.record(pop(rows), "STREAM", "case pass paced adjacent poll_us on vi_in vi_out "
                  "setup_lo setup_hi start polls reg stable clear" + (" delay_us" if pace else ""))
    name = r["case"]
    expected = _treatment(n, pace)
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
                if start - prev < r.get("delay_us", 50) * 375 // 8:  # Count, 46.875 MHz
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


def _pace_summary(cases):
    """Score the frozen .75 response on actual DAT-end to next DAT-start gaps."""
    totals = {}
    for name, repeat, delay in (("queued", 0, 0), ("immediate", 1, 0),
                                ("short", 1, 20), ("wide", 1, 80)):
        group = [c for c in cases if (c["paced"], c["delay_us"]) == (repeat, delay)]
        clean = [c["trace"] for c in group if c["on"] and not c["trace"]["problems"]]
        info = dict(clean=len(clean), delay_us=delay, wall_count=mean(c["wall_count"] for c in group),
                    off_wall_count=mean(c["wall_count"] for c in group if not c["on"]),
                    on_wall_count=mean(c["wall_count"] for c in group if c["on"]),
                    later_count=mean(c["later_count"] for c in group),
                    max_batch=max(max(c["batches"]) for c in group))
        if clean:
            gaps, dat, errors, target_errors = [], [], [], []
            for t in clean:
                t["gaps_ns"] = [s-d for s, d in zip(t["spacing_ns"], t["dat_ns"])]
                t["train_ns"] = sum(t["spacing_ns"]) + t["dat_ns"][-1]
                t["predicted_ns"] = [max(549180, 610490-g) for g in t["gaps_ns"]]
                t["residual_ns"] = [v-p for v, p in zip(t["dat_ns"][1:], t["predicted_ns"])]
                for g, d, err in zip(t["gaps_ns"], t["dat_ns"][1:], t["residual_ns"]):
                    gaps.append(g)
                    dat.append(d)
                    errors.append(err)
                    if delay in (20, 80) and 5000 <= g - delay*1000 <= 15000:
                        target_errors.append(err)
            info.update(first_dat_ns=mean(t["first_dat_ns"] for t in clean),
                        train_ns=mean(t["train_ns"] for t in clean),
                        later_train_ns=mean(t["train_ns"]-t["first_dat_ns"] for t in clean),
                        gap_ns=mean(gaps), min_gap_ns=min(gaps), max_gap_ns=max(gaps),
                        dat_ns=mean(dat), error_ns=mean(errors), mae_ns=mean(map(abs, errors)),
                        in_target=len(target_errors),
                        target_mae_ns=mean(map(abs, target_errors)) if target_errors else None)
        totals[name] = info
    return totals


def verify(lines, *, pace=False):
    rows = deque(lines)
    if pop(rows) != sd.BOOT or pop(rows) != (PACE_PLAN if pace else PLAN):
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
    cases = [_case(rows, n, pace) for n in range(32)]
    if pop(rows) != END or rows:
        raise ValueError("unexpected stream terminal")
    return dict(mode="image_c", timing_usable=True, lba=f["lba"], prefill_job=warm["prefill_job"],
                cases=cases, summary=_pace_summary(cases) if pace else _totals(cases))
