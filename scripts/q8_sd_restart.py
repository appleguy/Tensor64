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
MASK = engine.MASK
pop = engine._pop


def _intervals(item):
    """Price the center from prefix close, so every job contributes its opening gap."""
    raw, unit = item["trace"], item["unit"]
    dat = raw["dat"]["pulses_ns"]
    dma = raw["dma"]["pulses_ns"]
    close = [max(d[1], t[1]) for d, t in zip(dma, dat)]
    width = 256 // unit
    end = 8 * width
    groups = []
    for i in range(8):
        left, right = i * width, (i + 1) * width
        groups.append(dict(first=left+1, jobs=width, sector=item.get("k", 102)+i*256,
                           span_ns=close[right]-close[left],
                           dat_ns=sum(b-a for a, b in dat[left+1:right+1]),
                           dat_gap_ns=sum(dat[j][0]-dat[j-1][1] for j in range(left+1, right+1))))
    item.update(groups=groups, center_ns=close[end]-close[0],
                center_active_ns=close[end]-min(dat[1][0], dma[1][0]),
                center_dat_ns=sum(g["dat_ns"] for g in groups),
                center_dat_gap_ns=sum(g["dat_gap_ns"] for g in groups),
                prefix_dat_ns=dat[0][1]-dat[0][0], raw_ns=close[-1]-min(dat[0][0], dma[0][0]))
    if "k" in item:
        item.update(tail_ns=close[-1]-close[end], tail_dat_ns=dat[-1][1]-dat[-1][0])
    else:
        item.update(tail230_ns=close[-2]-close[end], tail68_ns=close[-1]-close[-2])


def _case(rows, f, index, value, phase):
    bundle = f["bundle"]
    name, tag = f"{bundle}{value}_{index}", "PHASE" if phase else "RESTART"
    unit, jobs = (256, 10) if phase else (value, 2048//value+3)
    p = sd.record(pop(rows), "PREFILL", "case source_lba sectors chunk tail reads bad ok")
    source = f.setdefault("source_lba", p["source_lba"])
    delta = source - f["lba"]
    if (not 0 < delta <= 2448-128 or delta % 128 == 0 or
            p != dict(case=name, source_lba=source, sectors=2448, chunk=128, tail=16, reads=20, bad=0, ok=1)):
        raise ValueError(f"{name}: invalid poison or verification")
    line = pop(rows)
    if not line.startswith(f"SDOV,{tag},case={name},source={bundle},"):
        raise ValueError(f"{name}: source or case order changed")
    keys = "arm k tail" if phase else "unit"
    r = sd.record(line.replace(",source=", ",bundle=", 1), tag,
                  f"case bundle {keys} jobs setup_lo setup_hi stage_lo stage_hi post_lo post_hi end "
                  "polls vi_in vi_out reg stable clear complete trace_ok readback bytes_bad guard_bad ok")
    if phase and (r["arm"], r["k"], r["tail"]) != (index, value, 400-value):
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
    item["trace"] = engine._trace(rows, marks, dict(r, start=origin), item, stream._watch_profile)
    if not item["trace"]["problems"]:
        _intervals(item)
    return item


def _summary(cases, phase):
    result = {}
    for source in "ab":
        for unit in (PHASE_K if phase else ORDER[:3]):
            group = [c for c in cases if c["source"] == source and c["k" if phase else "unit"] == unit]
            key = source + str(unit)
            metrics = result[key] = {k: mean(c[k] for c in group) for k in
                                     ("setup_count", "stage_count", "post_count", "wall_count", "after_post_count")}
            metrics["clean_traces"] = sum(not c["trace"]["problems"] for c in group)
            if metrics["clean_traces"] != 2:
                continue
            tails = ("tail", "tail_dat") if phase else ("tail230", "tail68")
            for k in ("center", "center_active", "center_dat", "center_dat_gap", "prefix_dat", "raw", *tails):
                metrics[k+"_count"] = mean(c[k+"_ns"] for c in group)*3/64
            if phase:
                ref = result[source+str(PHASE_K[0])]
                if "center_count" in ref:
                    for k in ("center", "center_dat", "center_dat_gap", "raw", "wall"):
                        metrics[f"{k}_delta_vs_144"] = metrics[k+"_count"]-ref[k+"_count"]
                metrics["center_dat_spread"] = abs(group[0]["center_dat_ns"]-group[1]["center_dat_ns"])*3/64
                continue
            for base in (256, 128):
                ref = result.get(source+str(base), {})
                if unit < base and "center_count" in ref:
                    extra = 2048//unit - 2048//base
                    for k in ("center", "center_dat", "center_dat_gap", "wall"):
                        metrics[f"{k}_per_extra_vs_{base}"] = (metrics[k+"_count"]-ref[k+"_count"])/extra
    return result


def verify(lines, phase=False):
    rows = deque(lines)
    if pop(rows) != sd.BOOT or pop(rows) != (PHASE_PLAN if phase else PLAN):
        raise ValueError("unexpected restart plan")
    if lines[-1] == sd.FALLBACK:
        reason = sd.record(pop(rows), "UNSUPPORTED", "reason")["reason"]
        if reason not in sd.REASONS | {"recorder_not_idle"} or len(rows) != 1:
            raise ValueError("invalid restart fallback")
        return dict(mode="fallback", reason=reason, timing_usable=False, trace_usable=False)
    files, cases = [], []
    for bundle, offset in zip("ab", (4896, 7344)):
        f = sd.record(pop(rows), "FILE", "bundle lba sectors offset cart contiguous block")
        if (not 0 < f["lba"] <= 2**32-2448 or
                f != dict(bundle=bundle, lba=f["lba"], sectors=2448, offset=offset,
                          cart=sd.BASE, contiguous=1, block=1) or
                (files and abs(files[0]["lba"]-f["lba"]) < 2448)):
            raise ValueError("invalid or overlapping restart windows")
        files.append(f)
        cases.extend(_case(rows, f, i, value, phase) for i, value in enumerate(PHASE_ORDER if phase else ORDER))
    if pop(rows) != (PHASE_END if phase else sd.CADENCE_END) or rows:
        raise ValueError("unexpected restart terminal")
    return dict(mode="image_c", timing_usable=True, trace_usable=all(not c["trace"]["problems"] for c in cases),
                files=files, cases=cases, summary=_summary(cases, phase))
