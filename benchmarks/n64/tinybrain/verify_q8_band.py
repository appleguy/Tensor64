"""Check a captured Q8 band log offline. Count values stay in the source clock."""

import argparse
from collections import deque
import json
import math
import sys
from statistics import mean


ORDER = ("runtime_pack", "preinterleaved", "preinterleaved", "runtime_pack")
STAGES = ("quant", "setup_cache", "repack_and_wb", "sp_in", "run_wait",
          "sp_out", "reduce", "winner")
SUMS = (524288, -520192, 2048, 0, -55296, -18432, -14336, 22528)
REDUCERS = ("ref_fp16", "live_fp16", "live_pos_fp16", "live_fp32")
BAND_STAGES = ("setup", "sp_in", "run_wait", "sp_out", "reduce", "winner")


def split(row, stages, total="total", *, residuals=None):
    counts = {name: int(row.get(name, -1)) for name in (*stages, total)}
    if not 0 < counts[total] < 2**32:
        raise ValueError(f"missing or invalid {total}")
    for stage in stages:
        minimum = 0 if stage == "repack_and_wb" else 1
        if not minimum <= counts[stage] < 2**32:
            raise ValueError(f"missing or invalid {stage}")
    residual = counts[total] - sum(counts[name] for name in stages)
    if residuals is not None:
        residuals.append(residual)
    elif residual:
        raise ValueError(f"stage sum differs from {total}")
    return counts


def summarize(samples, total):
    return {arm: {"totals": [r[total] for r in records],
                  "mean_count": {k: mean(r[k] for r in records) for k in records[0]}}
            for arm, records in samples.items()}


def check_packing(read):
    samples = {arm: [] for arm in ORDER}
    for index, arm in enumerate(ORDER):
        key = {"arm": arm, "pass": index}
        read("TIMED_CHECK", **key, calls=48, logits=128, winner=80, errors=0)
        counts = split(read("COUNT", **key), STAGES)
        if bool(counts["repack_and_wb"]) != (arm == "runtime_pack"):
            raise ValueError(f"unexpected repack cost on pass {index}")
        samples[arm].append(counts)
    return summarize(samples, "total")


def endpoints(row, pivot, total, tail):
    points = [int(row.get(k, -1)) for k in ("start", pivot, "end")]
    if any(not 0 <= t < 2**32 for t in points):
        raise ValueError("invalid Count endpoint")
    start, middle, end = points
    if ((end-start) % 2**32 != total or (end-middle) % 2**32 != tail
            or (middle-start) % 2**32 != total-tail):
        raise ValueError("Count endpoints disagree with stage totals")
    return points


def check_break_status(row, enabled):
    value = int(row.get("sp_status", "-1"), 0)
    # HALT and BROKE set, DMA idle, interrupt-on-BREAK as requested.
    if not 0 <= value < 2**32 or value & 0x4f != 3 + 64 * enabled:
        raise ValueError("unexpected SP status after BREAK")
    return value


def check_reducers(read, residuals=None, *, padded=False, break_test=False):
    # PREP_COUNT covers one vector. None of the following bands repeats it.
    prep = split(read("PREP_COUNT"), ("quant", "writeback"))
    extra = {}
    if padded:
        extra["prep_stamps"] = endpoints(read("PREP_STAMP"), "quantized", prep["total"],
                                         prep["writeback"])
        extra["padded_passes"] = []
    samples = {}
    if break_test:
        if not padded:
            raise ValueError("expected padded stamps for BREAK comparison")
        extra["break_control"] = True
        pos, wide = REDUCERS[-2:]
        order = (pos, pos, wide, wide, wide, wide, pos, pos)
        flags = (1, 0, 0, 1, 1, 0, 0, 1)
    else:
        order = REDUCERS + REDUCERS[::-1]
    for index, arm in enumerate(order * (3 if padded else 1)):
        key = {"arm": arm, "pass": index}
        read("REDUCE_CHECK", fixture="dyadic", **key, calls=48, logits=128,
             winner=80, bit_errors=0)
        count = split(read("REDUCE_COUNT", **key), BAND_STAGES, "band_total", residuals=residuals)
        label = arm
        if padded:
            row = read("REDUCE_STAMP", **key)
            start, last, end = endpoints(row, "last", count["band_total"], count["winner"])
            vi = {k: int(row.get(k, -1)) for k in ("vi_in", "vi_out")}
            if any(not 0 <= t < 1024 for t in vi.values()):
                raise ValueError("invalid VI_CURRENT sample")
            sample = dict(**key, **count, **vi, start=start, last=last, end=end)
            if break_test:
                flag = flags[index % len(flags)]
                state = read("BREAK_STATE", **key, intr_break=flag, cpu_irq=1, sp_irq_mask=1)
                sample.update(intr_break=flag, sp_status=check_break_status(state, flag))
                label += f"_intr{flag}"
            extra["padded_passes"].append(sample)
        samples.setdefault(label, []).append(count)
    if break_test:
        check_break_status(read("BREAK_RESTORE", intr_break=1), 1)
    read("FINITE_DECODE", patterns=63488, positive_normals=30720, export_values=9216, errors=0)
    for fixture, winner in (("signed_finite", 83), ("positive_normal", 89)):
        for arm in REDUCERS:
            if fixture == "signed_finite" and arm == "live_pos_fp16":
                continue
            read("REDUCE_CHECK", fixture=fixture, arm=arm, **{"pass": 0},
                 calls=48, logits=128, winner=winner, bit_errors=0)
    return {"vector_prep": prep, "bands": summarize(samples, "band_total"), **extra}


def checked_prefix(rows):
    """Consume the shared signed-block and 128-row arithmetic controls."""
    def read(kind, **expected):
        row = rows.popleft() if rows else None
        if not row or row[:2] != ["Q8", kind]:
            raise ValueError(f"expected Q8,{kind}, got {row}")
        fields = dict(item.split("=", 1) for item in row[2:])
        if len(fields) != len(row) - 2:
            raise ValueError(f"duplicate field in {kind}")
        for name, value in expected.items():
            if fields.get(name) != str(value):
                raise ValueError(f"{kind} expected {name}={value}, got {fields.get(name)}")
        return fields

    for lane, value in enumerate(SUMS):
        read("BLOCK", lane=lane, sum=value, expected=value)
    read("BLOCK_END", calls=1, errors=0)
    band = read("BAND", calls=48, block_sums=3072, logits=128, errors=0,
                integer_winner=80, float_winner=80)
    for name in ("max_float_error", "relative_rms"):
        error = float(band.get(name, "nan"))
        if not math.isfinite(error) or error < 0:
            raise ValueError(f"missing or invalid {name}")
    return read


def verify(lines, *, diagnose_splits=False):
    """Validate the fixture. Diagnostics retain rejected totals and report every residual."""
    rows = deque(line.strip().split(",") for line in lines if line.startswith("Q8,"))
    read = checked_prefix(rows)
    if rows and rows[0][1] == "PREP_COUNT":
        residuals = [] if diagnose_splits else None
        padded = len(rows) > 1 and rows[1][1] == "PREP_STAMP"
        break_test = any(row[1] == "BREAK_STATE" for row in rows)
        result = check_reducers(read, residuals, padded=padded, break_test=break_test)
        if diagnose_splits:
            result["residuals"] = residuals
            result["stage_timing"] = "rejected" if any(residuals) else "closed"
    elif diagnose_splits:
        raise ValueError("expected REDUCE_COUNT rows")
    else:
        result = check_packing(read)
    for flag in range(2 if result.get("break_control") else 1):
        read("EXPORT", tiles=48, disk_bytes=104448, code_bytes=98304, scale_bytes=6144,
             sums=3072, errors=0)
        if result.get("break_control"):
            read("BREAK_SUMS", intr_break=flag, calls=48, sums=3072, errors=0)
    if result.get("break_control"):
        check_break_status(read("BREAK_RESTORE", intr_break=1), 1)
    read("END", **{"pass": 1}, errors=0)
    if rows:
        raise ValueError("multiple Q8 captures in one log")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", nargs="?", type=argparse.FileType("r"), default=sys.stdin)
    args = parser.parse_args()
    try:
        print(json.dumps(verify(args.log), indent=2))
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
