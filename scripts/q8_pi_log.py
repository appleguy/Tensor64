"""Read the Q8 PI waveform fixture, including the explicit Ares fallback."""

from pathlib import Path
from statistics import mean, median
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "codesign/event_sim"))
import sc64_trace as trace  # noqa: E402


BEGIN = "Q8PI,BEGIN,weights_offset=0x60000,scales_offset=0x78000"
END = "Q8PI,END,mode=image_c,cases=4,errors=0"
FALLBACK = "Q8PI,END,mode=fallback,cases=4,errors=0"
CASES = ("off0", "on1", "on2", "off3")
TAGS = (0x6101, 0x6102, 0x6103, 0x6104)
PLANES = (("weights", 98304, 0x60000), ("scales", 6144, 0x78000))


def payload_windows(capture):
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
    return windows


def verify(lines):
    """Accept one complete four-case guest and distinguish timer/trace evidence."""
    if not lines or lines[0] != BEGIN or lines[-1] not in (END, FALLBACK):
        raise ValueError("incomplete Q8PI stream")
    measured = lines[-1] == END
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

    probes = {}
    if measured:
        probes = trace.parse(lines)
        if tuple(probes) != CASES[1:3]:
            raise ValueError("expected two enabled recorder windows")
    elif next(rows, "") not in ("Q8PI,UNSUPPORTED,reason=sc64_recorder_signature",
                                "Q8PI,UNSUPPORTED,reason=operator_build_required"):
        raise ValueError("missing fallback reason")
    results = {}
    for i in range(4):
        case = CASES[i] if measured else f"fallback{i}"
        marks = []
        if measured:
            for tag in TAGS:
                f = record("MARK," + case, "tag lo hi")
                lo, hi = trace.uint(f["lo"], 32), trace.uint(f["hi"], 32)
                if trace.uint(f["tag"], 16) != tag or ((hi-lo) & trace.MASK) >= 2**31:
                    raise ValueError("invalid Count bracket")
                marks.append((lo, hi))
        spans = {}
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
        results[case] = dict(counts=spans, total=sum(spans.values()))
        if case in probes:
            capture = probes[case]
            if capture.problems or capture.control != 0x15:
                raise ValueError(f"{case}: invalid recorder window")
            results[case]["trace"] = capture.summary()
            results[case]["windows"] = payload_windows(capture)
    if next(rows, None) != lines[-1] or next(rows, None) is not None:
        raise ValueError("unexpected Q8PI records")
    result = dict(mode="image_c" if measured else "fallback", cases=results,
                  count_check=diagnostics, timing_usable=measured and not diagnostics["padded"]["mismatches"])
    if measured:
        on = mean(results[k]["total"] for k in CASES[1:3])
        off = mean(results[k]["total"] for k in CASES[::3])
        result.update(on_count=on, off_count=off, recorder_delta_count=on-off)
    return result
