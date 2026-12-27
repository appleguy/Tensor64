"""Equal-byte command sweep, with distinct recorder and CPU timelines."""
from collections import deque
from statistics import mean

import q8_sd_engine as engine
import q8_sd_log as sd
import q8_sd_stream as stream

PLAN = ("SDOV,RESTART_PLAN,windows=4896/7344,prefix=102,center=2048,units=256/128/64,"
        "tail=230/68,sectors=2448,poll_us=50,control=0x09,vi_target=178,order=256/128/64/64/128/256")
ORDER = (256, 128, 64, 64, 128, 256)
PHASE_K = (144, 145, 146, 148, 152, 160, 176, 204)
PHASE_ORDER = PHASE_K + PHASE_K[::-1]
PHASE_PLAN = ("SDOV,PHASE_PLAN,windows=4896/7344,k=144/145/146/148/152/160/176/204,"
              "center=8x256,tail=400-k,sectors=2448,jobs=10,poll_us=50,control=0x09,"
              "vi_target=178,order=forward/reverse,cases=32")
PHASE_END = "SDOV,END,mode=image_c,cases=32,errors=0"
HOLDOUT_OFFSETS = (4896, 7344, 9792, 12240, 14688, 17136)
HOLDOUT_ORDER = (144, 160, 160, 144)
HOLDOUT_PLAN = ("SDOV,PHASE_HOLDOUT_PLAN,windows=4896/7344/9792/12240/14688/17136,"
                "k=144/160/160/144,center=8x256,tail=400-k,sectors=2448,jobs=10,"
                "poll_us=50,control=0x09,vi_target=178,controls=a/b,cases=24")
HOLDOUT_END = "SDOV,END,mode=image_c,cases=24,errors=0"
CROSS_PLAN = ("SDOV,PHASE_CROSS_PLAN,windows=4896/7344,k=144/204,d=144/204,center=8x256,"
              "tail=400-k,sectors=2448,jobs=10,poll_us=50,control=0x09,vi_target=178,"
              "order=144:144/204:144/204:204/144:204/reverse,origin=0x02020000,"
              "min=0x02018800,end=0x02159800,cases=16")
CROSS_END = "SDOV,END,mode=image_c,cases=16,errors=0"
CROSS_PAIRS = ((144, 144), (204, 144), (204, 204), (144, 204))
CROSS_ORIGIN = 0x02020000
SPLIT_ORDER = (0, 96, 112, 128, 128, 112, 96, 0)
SPLIT_PLAN = ("SDOV,PHASE_SPLIT_PLAN,windows=4896/7344,k=144/160,cut=0/96/112/128/128/112/96/0,"
              "groups=8,group_sectors=256,tail=400-k,jobs=10/18,poll_us=50,control=0x09,"
              "vi_target=178,cases=32")
MASK = engine.MASK
pop = engine._pop


def _intervals(item):
    """Price the center from prefix close, so every job contributes its opening gap."""
    raw, unit = item["trace"], item["unit"]
    dat = raw["dat"]["pulses_ns"]
    dma = raw["dma"]["pulses_ns"]
    close = [max(d[1], t[1]) for d, t in zip(dma, dat)]
    width = 2 if item.get("cut") else 256 // unit
    end = 8 * width
    groups = []
    for i in range(8):
        left, right = i * width, (i + 1) * width
        groups.append(dict(first=left+1, jobs=width, sector=item.get("k", 102)+i*256,
                           span_ns=close[right]-close[left],
                           dat_ns=sum(b-a for a, b in dat[left+1:right+1]),
                           dat_gap_ns=sum(dat[j][0]-dat[j-1][1] for j in range(left+1, right+1))))
    if "cut" in item:
        cut = item["cut"]
        for g in groups:
            j = g["first"]
            g.update(first_dat_ns=dat[j][1]-dat[j][0],
                     second_dat_ns=dat[j+1][1]-dat[j+1][0] if cut else 0,
                     second_sector=g["sector"]+cut if cut else None,
                     dat_outer_gap_ns=dat[j][0]-dat[j-1][1],
                     dat_inner_gap_ns=dat[j+1][0]-dat[j][1] if cut else 0)
        item.update(center_inner_gap_ns=sum(g["dat_inner_gap_ns"] for g in groups),
                    center_outer_gap_ns=sum(g["dat_outer_gap_ns"] for g in groups))
    item.update(groups=groups, center_ns=close[end]-close[0],
                center_active_ns=close[end]-min(dat[1][0], dma[1][0]),
                center_dat_ns=sum(g["dat_ns"] for g in groups),
                center_dat_gap_ns=sum(g["dat_gap_ns"] for g in groups),
                prefix_dat_ns=dat[0][1]-dat[0][0], raw_ns=close[-1]-min(dat[0][0], dma[0][0]))
    if "k" in item:
        item.update(tail_ns=close[-1]-close[end], tail_dat_ns=dat[-1][1]-dat[-1][0])
    else:
        item.update(tail230_ns=close[-2]-close[end], tail68_ns=close[-1]-close[-2])


def _reads(base, stripe):
    """Count PI chunks in sectors, restarting at each firmware stripe if needed."""
    chunks = pos = 0
    while pos < 2448:
        pos += min(128, 256 - (base//512+pos) % 256, stripe - pos % stripe, 2448-pos)
        chunks += 1
    return chunks


def _case(rows, f, index, value, phase, d=None, cut=None):
    bundle = f["bundle"]
    name = f"{bundle}{value}_{index}" if d is None else f"{bundle}{value}_{d}_{index}"
    tag = "PHASE_CROSS" if d is not None else "PHASE" if phase else "RESTART"
    unit, jobs = (256, 10) if phase else (value, 2048//value+3)
    if cut is not None:
        name = f"{bundle}{value}_{cut}_{index}"
        tag, jobs = "PHASE_SPLIT", 18 if cut else 10
    poison = " cart pi_reads" if d is not None else ""
    p = sd.record(pop(rows), "PREFILL", f"case source_lba sectors chunk tail reads{poison} bad ok")
    if d is not None:
        base = CROSS_ORIGIN + (d-value)*512
        stage_end = base + 2448*512
        if (not 0x02018800 <= base < stage_end <= 0x02159800 or p.pop("cart") != base or
                p.pop("pi_reads") != _reads(base, 128)):
            raise ValueError(f"{name}: wrong shifted prefill address or page cuts")
    source = f.setdefault("source_lba", p["source_lba"])
    delta = source - f["lba"]
    if (not 0 < delta <= 2448-128 or delta % 128 == 0 or
            p != dict(case=name, source_lba=source, sectors=2448, chunk=128, tail=16, reads=20, bad=0, ok=1)):
        raise ValueError(f"{name}: invalid poison or verification")
    line = pop(rows)
    if not line.startswith(f"SDOV,{tag},case={name},source={bundle},"):
        raise ValueError(f"{name}: source or case order changed")
    keys = "arm k cut tail" if cut is not None else "arm k tail" if phase else "unit"
    if d is not None:
        keys = "arm k d tail jobs stage_base stage_end center_lba center_cart"
    else:
        keys += " jobs"
    checks = "readback_pi " if d is not None else ""
    r = sd.record(line.replace(",source=", ",bundle=", 1), tag,
                  f"case bundle {keys} setup_lo setup_hi stage_lo stage_hi post_lo post_hi end "
                  f"polls vi_in vi_out reg stable clear complete trace_ok readback {checks}bytes_bad guard_bad ok")
    if d is not None and (r["d"] != d or (r["stage_base"], r["stage_end"]) != (base, stage_end)
                          or r["center_lba"] != f["lba"]+value or r["center_cart"] != CROSS_ORIGIN+d*512
                          or r["readback_pi"] != _reads(base, 2448)):
        raise ValueError(f"{name}: wrong destination, LBA or PI readback geometry")
    if r.get("cut") != cut or (phase and (r["arm"], r["k"], r["tail"]) != (index, value, 400-value)):
        raise ValueError(f"{name}: wrong phase or sector count")
    if (r.get("unit", 256) != unit or r["jobs"] != jobs or r["vi_in"] not in (178, 179) or r["vi_out"] > 1023
            or not 1 <= r["polls"] <= 2048 or r["bytes_bad"] or r["guard_bad"]
            or any(r[k] != 1 for k in ("clear", "stable", "complete", "trace_ok", "readback", "ok"))):
        raise ValueError(f"{name}: invalid plan, completion, readback or guard")
    marks = [pop(rows), pop(rows)]
    first, last = (engine._mark(row, name, tag) for row, tag in zip(marks, engine.TAGS))
    origin = r["post_lo"]
    s0, s1, d0, d1, m0, m1 = ((origin-t) & MASK for t in
                              (r["setup_lo"], r["setup_hi"], r["stage_lo"], r["stage_hi"], *first))
    posted, end, c0, c1 = ((t-origin) & MASK for t in (r["post_hi"], r["end"], *last))
    if not (2**31 > s0 > s1 >= d0 > d1 >= m0 > m1 > 0 and
            0 < posted < end <= c0 < c1 < 2**31 and end < 4687500):
        raise ValueError(f"{name}: invalid setup, staging or marker order")
    previous, head = posted, 0
    polls, lows, highs = [], [], []
    for i in range(r["polls"]):
        p = sd.record(pop(rows), "POLL", "case index lo hi status")
        lo, hi = ((p[k]-origin) & MASK for k in ("lo", "hi"))
        status = p["status"]
        seen = status >> 16 & 63
        if ((p["case"], p["index"]) != (name, i) or not previous <= lo < hi <= end
                or (i and lo-previous < 2343) or status >> 28 != 8 or status & 63 != jobs
                or not head <= seen <= jobs or (seen == jobs and status & 0x8000)
                or (seen == jobs) != (i == r["polls"]-1)):
            raise ValueError(f"{name}: incorrect HEAD read, cadence, or queue completion")
        polls.append(dict(lo=lo, hi=hi, head=seen, status=status))
        lows.extend([lo]*(seen-head))
        highs.extend([hi]*(seen-head))
        head, previous = seen, hi
    if previous != end:
        raise ValueError(f"{name}: terminal Count does not match final HEAD")
    item = dict(case=name, source=bundle, unit=unit, jobs=jobs, origin_count=origin,
                vi_in=r["vi_in"], vi_out=r["vi_out"], setup_count=s0-s1, stage_count=d0-d1,
                post_count=posted, wall_count=end, after_post_count=end-posted, polls=polls,
                observed_lo_ticks=lows, observed_ticks=highs)
    if phase:
        item.update(arm=index, k=value, tail=r["tail"])
    if cut is not None:
        item["cut"] = cut
    if d is not None:
        item.update(d=d, stage_base=base, stage_end=stage_end, center_lba=r["center_lba"],
                    center_cart=r["center_cart"], readback_pi=r["readback_pi"], prefill_pi=_reads(base, 128))
    item["trace"] = engine._trace(rows, marks, dict(r, start=origin), item, stream._watch_profile)
    if not item["trace"]["problems"]:
        _intervals(item)
    return item


def _summary(cases, phase, crossed, holdout=False):
    result = {}
    sizes = HOLDOUT_ORDER[:2] if holdout else PHASE_K if phase else ORDER[:3]
    axes = CROSS_PAIRS if crossed else [(v, None) for v in sizes]
    for source in dict.fromkeys(c["source"] for c in cases):
        for unit, d in axes:
            group = [c for c in cases if c["source"] == source and c["k" if phase else "unit"] == unit
                     and c.get("d") == d]
            key = source + str(unit) + (f"_{d}" if crossed else "")
            metrics = result[key] = {k: mean(c[k] for c in group) for k in
                                     ("setup_count", "stage_count", "post_count", "wall_count", "after_post_count")}
            metrics["clean_traces"] = sum(not c["trace"]["problems"] for c in group)
            if metrics["clean_traces"] != 2:
                continue
            tails = ("tail", "tail_dat") if phase else ("tail230", "tail68")
            for k in ("center", "center_active", "center_dat", "center_dat_gap", "prefix_dat", "raw", *tails):
                metrics[k+"_count"] = mean(c[k+"_ns"] for c in group)*3/64
            if phase:
                metrics["center_dat_spread"] = abs(group[0]["center_dat_ns"]-group[1]["center_dat_ns"])*3/64
                if crossed:
                    continue
                ref = result[source+str(PHASE_K[0])]
                if "center_count" in ref:
                    for k in ("center", "center_dat", "center_dat_gap", "raw", "wall"):
                        metrics[f"{k}_delta_vs_144"] = metrics[k+"_count"]-ref[k+"_count"]
                continue
            for base in (256, 128):
                ref = result.get(source+str(base), {})
                if unit < base and "center_count" in ref:
                    extra = 2048//unit - 2048//base
                    for k in ("center", "center_dat", "center_dat_gap", "wall"):
                        metrics[f"{k}_per_extra_vs_{base}"] = (metrics[k+"_count"]-ref[k+"_count"])/extra
        if crossed:
            groups = [result[f"{source}{k}_{d}"] for k, d in CROSS_PAIRS]
            if all(x["clean_traces"] == 2 for x in groups):
                contrasts = result[source+"_effects"] = {}
                for metric in ("center_dat", "center_dat_gap", "raw", "wall"):
                    aa, ba, bb, ab = (g[metric+"_count"] for g in groups)
                    contrasts.update({metric+"_source_at_144": ba-aa, metric+"_source_at_204": bb-ab,
                                      metric+"_cart_at_144": ab-aa, metric+"_cart_at_204": bb-ba,
                                      metric+"_interaction": (bb-ba)-(ab-aa)})
    return result


def _split_summary(cases):
    """Count each internal restart against an equal-byte unsplit group at the same location."""
    summary = {}
    for source in "ab":
        for k in (144, 160):
            base = None
            for cut in SPLIT_ORDER[:4]:
                pair = [c for c in cases if (c["source"], c["k"], c["cut"]) == (source, k, cut)]
                item = summary[f"{source}{k}_{cut}"] = {
                    field: mean(c[field] for c in pair) for field in
                    ("setup_count", "stage_count", "post_count", "wall_count", "after_post_count")}
                item["clean_traces"] = sum(not c["trace"]["problems"] for c in pair)
                if item["clean_traces"] != 2:
                    continue
                for field in ("center", "center_dat", "center_dat_gap", "center_inner_gap", "center_outer_gap",
                              "prefix_dat", "tail_dat", "raw"):
                    item[field+"_count"] = mean(c[field+"_ns"] for c in pair)*3/64
                item["center_dat_spread"] = abs(pair[0]["center_dat_ns"]-pair[1]["center_dat_ns"])*3/64
                if not cut:
                    base = item
                elif base is not None:
                    for field in ("center", "center_dat", "center_dat_gap", "center_outer_gap",
                                  "raw", "wall", "stage"):
                        item[field+"_delta"] = item[field+"_count"] - base[field+"_count"]
                    item["dat_per_restart"] = item["center_dat_delta"]/8
    return summary


def verify(lines, phase=False, crossed=False, split=False, holdout=False):
    phase = phase or crossed or split or holdout
    plan = SPLIT_PLAN if split else CROSS_PLAN if crossed else PHASE_PLAN if phase else PLAN
    terminal = CROSS_END if crossed else PHASE_END if phase else sd.CADENCE_END
    offsets = (4896, 7344)
    if holdout:
        plan, terminal, offsets = HOLDOUT_PLAN, HOLDOUT_END, HOLDOUT_OFFSETS
    rows = deque(lines)
    if pop(rows) != sd.BOOT or pop(rows) != plan:
        raise ValueError("unexpected restart plan")
    if lines[-1] == sd.FALLBACK:
        extra = {}
        if holdout and rows and rows[0].startswith("SDOV,PHASE_ERROR,source="):
            err = sd.record(pop(rows).replace(",source=", ",bundle=", 1), "PHASE_ERROR", "bundle reason")
            if (err["bundle"] not in tuple("abcdef") or
                    err["reason"] not in sd.REASONS | {"no_distinct_source"}):
                raise ValueError("invalid window preflight error")
            extra["preflight"] = dict(source=err["bundle"], reason=err["reason"])
        reason = sd.record(pop(rows), "UNSUPPORTED", "reason")["reason"]
        allowed = {extra["preflight"]["reason"]} if extra else sd.REASONS | {"recorder_not_idle"}
        if reason not in allowed or len(rows) != 1:
            raise ValueError("invalid restart fallback")
        return dict(mode="fallback", reason=reason, timing_usable=False, trace_usable=False, **extra)
    files, cases = [], []
    for bundle, offset in zip("abcdef", offsets):
        f = sd.record(pop(rows), "FILE", "bundle lba sectors offset cart contiguous block")
        if (not 0 < f["lba"] <= 2**32-2448 or
                f != dict(bundle=bundle, lba=f["lba"], sectors=2448, offset=offset,
                          cart=CROSS_ORIGIN if crossed else sd.BASE, contiguous=1, block=1) or
                any(abs(prev["lba"]-f["lba"]) < 2448 for prev in files)):
            raise ValueError("invalid or overlapping restart windows")
        files.append(f)
        if split:
            for i, cut in enumerate(SPLIT_ORDER*2):
                cases.append(_case(rows, f, i, 144 if i < 8 else 160, True, cut=cut))
            continue
        sizes = HOLDOUT_ORDER if holdout else PHASE_ORDER if phase else ORDER
        order = CROSS_PAIRS + CROSS_PAIRS[::-1] if crossed else [(v, None) for v in sizes]
        cases.extend(_case(rows, f, i, value, phase, d) for i, (value, d) in enumerate(order))
    if pop(rows) != terminal or rows:
        raise ValueError("unexpected restart terminal")
    return dict(mode="image_c", timing_usable=True, trace_usable=all(not c["trace"]["problems"] for c in cases),
                files=files, cases=cases,
                summary=_split_summary(cases) if split else _summary(cases, phase, crossed, holdout))
