"""Read the Q8 PI waveform fixture, including the explicit Ares fallback."""

from pathlib import Path
from statistics import mean, median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "codesign/event_sim"))
import sc64_trace as trace  # noqa: E402


BEGIN = "Q8PI,BEGIN,weights_offset=0x60000,scales_offset=0x78000"
END = "Q8PI,END,mode=image_c,cases=4,errors=0"
PHASE_END = "Q8PI,END,mode=image_c,cases=8,errors=0"
FALLBACK = "Q8PI,END,mode=fallback,cases=4,errors=0"
CASES = ("off0", "on1", "on2", "off3")
PHASE_CASES = ("active0", "blank0", "blank1", "active1",
               "active2", "blank2", "blank3", "active3")
MIXED_CASES = ("a2b0", "b2a0", "b2a1", "a2b1", "a2b2", "b2a2", "b2a3", "a2b3")
DITHER_CASES = ("low0", "high0", "high1", "low1", "low2", "high2", "high3", "low3")
TAGS = (0x6101, 0x6102, 0x6103, 0x6104)
PLANES = (("weights", 98304, 0x60000), ("scales", 6144, 0x78000))


def pause_edge(pauses, *, initial_active, threshold=700):
    """Estimate the single change in frequent long /RD pauses, in intervals.

    Use the cumulative deviation of the long-gap indicator from 1/4. In
    this display profile about half the active intervals and very few blank
    intervals exceed the reference threshold. A flat series has no edge.
    """
    scores = [0]
    for value in pauses:
        scores.append(scores[-1] + (3 if value >= threshold else -1))
    change = max(scores) if initial_active else min(scores)
    if change in (scores[0], scores[-1]):
        return None
    return scores.index(change)


def shoulder_index(pauses, sustained, after_edge):
    """First post-edge group of modest pauses before sustained long pauses."""
    if sustained is None:
        return None
    for i in range(sustained-11):
        if not 520 <= pauses[i] <= 540 or not after_edge(i):
            continue
        window = pauses[i:i+12]
        if max(window) < 650 and sum(520 <= t <= 540 for t in window) >= 5:
            return i
    return None


def payload_windows(capture, *, mixed=False, launch_origin=None, reference=None):
    """Read only data latches between tagged calls, excluding PI register I/O."""
    windows = {}
    tags = [e for e in capture.events if e.kind == 4 and e.value]
    if [e.value for e in tags] != list(TAGS):
        raise ValueError(f"{capture.case}: missing or reordered FPGA markers")
    for i, (label, length, offset) in enumerate(PLANES):
        start, end = tags[2*i:2*i+2]
        active = [e for e in capture.events if start.ns < e.ns < end.ns]
        latches = [e for e in active if e.kind == 1 and e.value == offset >> 11]
        if len(latches) != 1:
            raise ValueError(f"{capture.case}: unrecognized {label} data latch")
        begin = latches[0]
        boundary = next((e for e in active if e.kind in (1, 3) and e.ns > begin.ns), None)
        # The exact fixture fixes the length and even strobe count. A trace
        # by itself preserves only count[16:1] and address[26:11].
        if boundary is None or boundary.kind != 3 or boundary.value != length // 4:
            raise ValueError(f"{capture.case}: unexpected {label} burst extent")
        gaps = [e for e in active if e.kind == 2 and begin.ns < e.ns < boundary.ns]
        windows[label] = dict(latch_to_end_ns=boundary.ns-begin.ns, gaps=len(gaps),
                              first_rd_ns=gaps[0].value*10 if gaps else None)
        # Only this aligned, fixed-size transfer and one gap per 128 bytes
        # permit a group cadence interpretation. Exclude the first /RD wait.
        if len(gaps) == length // 128 and all(g.value != 4095 for g in gaps):
            pauses = [g.value * 10 for g in gaps[1:]]
            intervals = [b.ns - a.ns for a, b in zip(gaps, gaps[1:])]
            windows[label].update(
                intervals=len(intervals), median_128B_ns=median(intervals),
                mean_128B_ns=mean(intervals), median_pause_ns=median(pauses),
                pause_sum_ns=sum(pauses), max_pause_ns=max(pauses),
                mean_nonpause_ns=mean(intervals)-mean(pauses))
            if mixed and label == "weights":
                # Keep equal-sized distant endpoints separate from the
                # transition. A trace alone cannot label the VI scanline.
                windows[label]["edges_256"] = {
                    name: dict(mean_128B_ns=mean(intervals[span]), mean_pause_ns=mean(pauses[span]))
                    for name, span in (("first", slice(256)), ("last", slice(-256, None)))}
                windows[label]["pause_bins_ns"] = [mean(pauses[i:i+64])
                                                   for i in range(0, len(pauses), 64)]
                if launch_origin is not None:
                    offsets = capture.alignment(launch_origin)
                    edges = {}
                    for threshold in (650, 700, 750):
                        index = pause_edge(pauses, initial_active=capture.case.startswith("a2b"),
                                           threshold=threshold)
                        if index is None:
                            edges[str(threshold)] = None
                            continue
                        # Pause i is at the end of gap[i] -> gap[i+1].
                        ns = gaps[index].ns
                        edges[str(threshold)] = dict(
                            intervals=index, fpga_ns=ns,
                            after_pi_start=[(ns + off) * 3/64 for off in offsets])
                    windows[label]["pause_edge"] = edges
                    if reference is not None and not capture.case.startswith("a2b"):
                        ref_lo, ref_hi = reference
                        change = edges["700"]
                        index = shoulder_index(
                            pauses, change["intervals"] if change else None,
                            lambda i: (gaps[i+1].ns + offsets[0])*3/64 >= ref_hi)
                        shoulder = None
                        if index is not None:
                            ns = gaps[index+1].ns
                            lo, hi = [(ns + off)*3/64 for off in offsets]
                            shoulder = dict(index=index, fpga_ns=ns, after_pi_start=[lo, hi],
                                            relative_to_reference=[lo-ref_hi, hi-ref_lo])
                        windows[label]["shoulder"] = shoulder
    return windows


def video_config(record, mixed=False, anchor=False, holdout=False):
    row = record("Q8PI,VI_CONFIG", "v_video v_sync start end active_target blank_target")
    d = {k: trace.uint(v, 32 if k == "v_video" else 10) for k, v in row.items()}
    start, end = (d["v_video"] >> 16) & 1023, d["v_video"] & 1023
    if mixed:
        targets = (390, 134) if holdout else (386, 130) if anchor else (370, 112)
        if ((start, end, d["start"], d["end"], d["v_sync"]) != (146, 402, 146, 402, 525)
                or (d["active_target"], d["blank_target"]) != targets):
            raise ValueError("incorrect mixed VI config")
        return d
    if ((d["start"], d["end"]) != (start, end) or not 112 <= start < end <= d["v_sync"]
            or d["active_target"] != (start + 33) & ~1 or d["active_target"] >= end
            or d["blank_target"] != (start - 112) & ~1):
        raise ValueError("inconsistent VI config")
    return d


def read_anchors(record, case, target, edge, vi_in, probe):
    samples = {}
    for kind, line in (("ref_target", target), ("ref_edge", edge), ("request", target)):
        row = record("Q8PI,VI_EDGE," + case, "kind target prev raw lo hi ok")
        if row.pop("kind") != kind or row.pop("ok") != "1":
            raise ValueError("invalid VI transition sample")
        v = {k: trace.uint(x, 32 if k in ("lo", "hi") else 10) for k, x in row.items()}
        if (v["target"] != line or v["raw"] & 1022 != line or v["prev"] + 2 != v["raw"]
                or (v["hi"]-v["lo"]) & trace.MASK >= 2**31):
            raise ValueError("unexpected VI transition")
        samples[kind] = v
    a, b, c = (samples[k] for k in ("ref_target", "ref_edge", "request"))
    ref = [(b["lo"]-a["hi"]) & trace.MASK, (b["hi"]-a["lo"]) & trace.MASK]
    field = (c["hi"] - a["hi"]) & trace.MASK
    if (not 0 < ref[0] <= ref[1] < 140625 or (a["raw"] ^ b["raw"]) & 1
            or not 468750 < field < 1125000):
        raise ValueError("inconsistent reference field")
    result = dict(edges=samples, reference_count=ref, field_count=field)
    if not probe:
        launch = record("Q8PI,PI_LAUNCH," + case, "vi_raw vi_lo vi_hi len_lo len_hi ok")
        if launch.pop("ok") != "1" or trace.uint(launch.pop("vi_raw"), 10) != vi_in:
            raise ValueError("inconsistent launch sample")
        result["launch"] = {k: trace.uint(v, 32) for k, v in launch.items()}
    return result


def launch_offsets(sample, pi_start, pi_end):
    request, launch = sample["edges"]["request"], sample["launch"]
    elapsed = [(pi_start - request[k]) & trace.MASK for k in ("hi", "lo")]
    before_vi = [(pi_start - launch[k]) & trace.MASK for k in ("vi_hi", "vi_lo")]
    length = [(launch[k]-pi_start) & trace.MASK for k in ("len_lo", "len_hi")]
    if (not 0 <= before_vi[0] <= before_vi[1] <= elapsed[0] <= elapsed[1] < 46875 or
            not 0 <= length[0] <= length[1] <= (pi_end-pi_start) & trace.MASK):
        raise ValueError("unordered launch stamps")
    lo, hi = sample["reference_count"]
    return dict(request_to_pi=elapsed, vi_to_pi=before_vi, pi_to_len=length,
                reference_after_pi_start=[lo-elapsed[1], hi-elapsed[0]])


def phase_span(record, config, case, *, probe=False, mixed=False, anchor=False):
    tag = ("MIXED" if mixed else "PHASE") + ("_PROBE" if probe else "")
    row = record(f"Q8PI,{tag},{case}", "phase on target vi_in " + ("vi_mid " if mixed else "") +
                 "vi_out ok")
    group = case[:-1]
    phase = "b2a" if group in ("low", "high") else group
    on = case[-1] in "12"
    initial = {"a2b": "active", "b2a": "blank"}.get(phase, phase)
    target = config[(group if group in ("low", "high") else initial) + "_target"]
    raw_in, raw_out = (trace.uint(row[k], 10) for k in ("vi_in", "vi_out"))
    lo, hi = raw_in & 0x3fe, raw_out & 0x3fe
    extra = {}
    if mixed:
        mid = extra["vi_mid"] = trace.uint(row["vi_mid"], 10)
        # A failure of the predicted crossing is data. Only check placement,
        # ordering, sample width and the no-wrap precondition here.
        valid = target == lo <= (mid & 0x3fe) <= hi < config["v_sync"]
    else:
        valid = target <= lo <= hi < (config["end"] if phase == "active" else config["start"])
    if (row["phase"] != phase or row["ok"] != "1" or row["on"] != str(int(on))
            or trace.uint(row["target"], 10) != target or not valid):
        raise ValueError(f"{case}: outside requested VI window")
    if anchor:
        edge = config["end" if initial == "active" else "start"]
        extra.update(read_anchors(record, case, target, edge, raw_in, probe))
    if not probe:
        for name, _, _ in PLANES:
            timing = record("Q8PI,DATA_TIMING," + case, "dataset latency pulse page release")
            if (timing["dataset"] != name or tuple(trace.uint(timing[k], 8)
                    for k in ("latency", "pulse", "page", "release")) != (40, 0, 15, 0)):
                raise ValueError(f"{case}: incorrect data timing")
    return dict(phase=phase, on=on, target=target, vi_in=raw_in, vi_out=raw_out, **extra)


def verify(lines, *, phase=False, mixed=False, anchor=False, dither=False, holdout=False):
    """Validate a PI guest, retaining emulator probes apart from timings."""
    anchor = anchor or dither or holdout
    mixed = mixed or anchor
    phase = phase or mixed
    terminal = PHASE_END if phase else END
    if not lines or lines[0] != BEGIN or lines[-1] not in (terminal, FALLBACK):
        raise ValueError("incomplete Q8PI stream")
    measured = lines[-1] == terminal
    if not measured and any(s.startswith(("TRC,", "TE ", "MARK,")) for s in lines):
        raise ValueError("recorder events on the fallback path")
    rows = iter(line for line in lines if not line.startswith(("TRC,", "TE ")))

    def record(kind, names):
        line = next(rows, "")
        if not line.startswith(kind + ","):
            raise ValueError(f"expected {kind}")
        fields = trace.fields(line[len(kind)+1:].split(","))
        if set(fields) != set(names.split()):
            raise ValueError(f"wrong fields for {kind}")
        return fields

    next(rows)
    diagnostics = {}
    for arm in ("immediate", "padded"):
        row = record("Q8PI,COUNT_CHECK", "arm pairs mismatches first_bad kept_bad")
        if row.pop("arm") != arm or row.pop("pairs") != "256":
            raise ValueError("incorrect Count diagnostic")
        d = {k: trace.uint(v, 32) for k, v in row.items()}
        n = d["mismatches"]
        if n > 256 or (n == 0 and (d["first_bad"] or d["kept_bad"])) or (
                n and d["first_bad"] == d["kept_bad"]):
            raise ValueError("inconsistent Count diagnostic")
        diagnostics[arm] = d

    config = video_config(record, mixed, anchor, holdout) if phase else None
    if dither:
        params = record("Q8PI,DITHER_CONFIG", "low_target high_target edge")
        if params != dict(low_target="128", high_target="132", edge="146"):
            raise ValueError("wrong VI dither plan")
        config.update(low_target=128, high_target=132)
    probes, video = {}, {}
    cases = DITHER_CASES if dither else MIXED_CASES if mixed else PHASE_CASES if phase else CASES
    enabled = cases[2:6] if phase else cases[1:3]
    if measured:
        probes = trace.parse(lines)
        if tuple(probes) != enabled:
            raise ValueError("wrong enabled recorder windows")
    elif next(rows, "") not in ("Q8PI,UNSUPPORTED,reason=sc64_recorder_signature",
                                "Q8PI,UNSUPPORTED,reason=operator_build_required"):
        raise ValueError("missing fallback reason")
    elif phase:
        for case in cases:
            video[case] = phase_span(record, config, case, probe=True, mixed=mixed, anchor=anchor)
    results = {}
    for case in cases if measured else (f"fallback{i}" for i in range(4)):
        marks = []
        if measured:
            if phase:
                video[case] = phase_span(record, config, case, mixed=mixed, anchor=anchor)
            for tag in TAGS:
                f = record("MARK," + case, "tag lo hi")
                lo, hi = trace.uint(f["lo"], 32), trace.uint(f["hi"], 32)
                if trace.uint(f["tag"], 16) != tag or ((hi-lo) & trace.MASK) >= 2**31:
                    raise ValueError("invalid Count bracket")
                marks.append((lo, hi))
        spans = {}
        stamps = []
        for j, (name, size, _) in enumerate(PLANES):
            p = record("PI," + case, "dataset bytes start end count bad")
            start, end, count = (trace.uint(p[k], 32) for k in ("start", "end", "count"))
            if (p["dataset"] != name or p["bytes"] != str(size) or p["bad"] != "0"
                    or not count or count != (end-start) & trace.MASK):
                raise ValueError(f"{case}: invalid PI sample")
            if marks and ((end - marks[2*j][1]) & trace.MASK > (marks[2*j+1][0] - marks[2*j][1]) & trace.MASK
                          or (start - marks[2*j][1]) & trace.MASK > (end - marks[2*j][1]) & trace.MASK):
                raise ValueError(f"{case}: PI sample outside markers")
            spans[name] = count
            stamps.append((start, end))
        results[case] = dict(counts=spans, total=sum(spans.values()))
        if mixed and measured:
            gap = (stamps[1][0] - stamps[0][1]) & trace.MASK
            if gap + sum(spans.values()) >= 375000:
                raise ValueError("mixed pair exceeds field guard")
            results[case].update(between_count=gap, wall_count=sum(spans.values())+gap)
            if anchor:
                video[case].update(launch_offsets(video[case], *stamps[0]))
        if case in probes:
            capture = probes[case]
            if capture.problems or capture.control != 0x15:
                raise ValueError(f"{case}: invalid recorder window")
            results[case]["trace"] = capture.summary()
            results[case]["windows"] = payload_windows(
                capture, mixed=mixed, launch_origin=stamps[0][0] if anchor else None,
                reference=video[case]["reference_after_pi_start"] if anchor else None)
            if anchor:
                ref_lo, ref_hi = video[case]["reference_after_pi_start"]
                for estimate in results[case]["windows"]["weights"].get("pause_edge", {}).values():
                    if estimate:
                        lo, hi = estimate["after_pi_start"]
                        estimate["relative_to_reference"] = [lo-ref_hi, hi-ref_lo]
    if next(rows, None) != lines[-1] or next(rows, None) is not None:
        raise ValueError("unexpected Q8PI records")
    result = dict(mode="image_c" if measured else "fallback", cases=results,
                  count_check=diagnostics, timing_usable=measured and not diagnostics["padded"]["mismatches"])
    if phase:
        result.update(vi_config=config, phases=video)
    if measured:
        on = mean(results[k]["total"] for k in enabled)
        off = mean(results[k]["total"] for k in cases if k not in enabled)
        result.update(on_count=on, off_count=off, recorder_delta_count=on-off)
        if phase:
            comparisons = {}
            groups = ("low", "high") if dither else ("a2b", "b2a") if mixed else ("active", "blank")
            for label in groups:
                samples = [results[label+str(i)] for i in range(4)]
                comparisons[label] = dict(
                    on_count=mean(s["total"] for s in samples[1:3]),
                    off_count=mean(s["total"] for s in samples[::3]),
                    planes={p: [s["counts"][p] for s in samples] for p, _, _ in PLANES})
            result["by_phase"] = comparisons
    return result
