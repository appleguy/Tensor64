#!/usr/bin/env python3
"""Summarize FP32 per-row scale GEMV timing and accuracy records."""

from __future__ import annotations

import argparse
import hashlib
import statistics
from collections import defaultdict
from pathlib import Path


def median(values: list[int]) -> int:
    return int(statistics.median(values))


def make_report(log: Path, rom: Path) -> str:
    raw = log.read_bytes()
    lines = raw.decode(errors="replace").splitlines()
    records: dict[str, list[list[str]]] = defaultdict(list)
    for line in lines:
        marker = line.find("T64BENCH,")
        if marker < 0:
            continue
        fields = line[marker:].split(",")
        if len(fields) >= 2:
            records[fields[1]].append(fields[2:])

    starts = records.get("START", [])
    if not starts:
        raise ValueError(f"No T64BENCH,START record in {log}")
    metadata = dict(
        field.split("=", 1) for field in ",".join(starts[0]).split(",") if "=" in field
    )
    ticks_per_second = int(metadata.get("ticks_per_sec", "46875000"))
    timings: dict[tuple[str, str], list[tuple[int, int, int, int, int, int, int]]] = defaultdict(list)
    for row in records.get("GEMV_SCALED_TIMING", []):
        if len(row) < 11:
            continue
        shape, path = row[:2]
        sample, prep, dot, command, coherency, epilogue, consume, full = map(
            int, row[2:10]
        )
        timings[(shape, path)].append(
            (prep, dot, command, coherency, epilogue, consume, full)
        )

    metadata_by_shape: dict[str, dict[str, int]] = {}
    for row in records.get("GEMV_SCALED_META", []):
        if len(row) < 3:
            continue
        shape = row[0]
        values = {"rows": int(row[1]), "k": int(row[2])}
        for field in row[3:]:
            if "=" in field:
                key, value = field.split("=", 1)
                values[key] = int(value)
        metadata_by_shape[shape] = values
    shapes = list(metadata_by_shape)
    if not shapes:
        raise ValueError(f"No GEMV_SCALED_META records in {log}")

    correctness = records.get("GEMV_SCALED_CORRECTNESS", [])
    mismatch_totals = [0, 0, 0]
    for row in correctness:
        if len(row) < 9:
            continue
        for i in range(3):
            mismatch_totals[i] += int(row[2 + i])

    rne_checks = records.get("GEMV_SCALED_RNE_CHECK", [])
    rne_mismatches = sum(int(row[0]) for row in rne_checks if len(row) >= 2)
    rne_cases = sum(int(row[1]) for row in rne_checks if len(row) >= 2)

    accuracy = records.get("GEMV_SCALED_ACCURACY", [])
    max_accuracy: dict[str, list[int]] = defaultdict(lambda: [0, 0, 0, 0])
    for row in accuracy:
        if len(row) < 6:
            continue
        shape = row[0]
        for i in range(4):
            max_accuracy[shape][i] = max(max_accuracy[shape][i], int(row[2 + i]))

    checksum_mismatches = 0
    for row in records.get("GEMV_SCALED_OUTPUT_CHECKSUMS", []):
        if len(row) >= 5 and row[2] != row[3]:
            checksum_mismatches += 1

    rom_hash = hashlib.sha256(rom.read_bytes()).hexdigest() if rom.exists() else "unavailable"
    log_hash = hashlib.sha256(raw).hexdigest()
    complete = bool(records.get("DONE"))
    warnings = sum("WARNING:" in line or "[unusual]" in line for line in lines)
    scale_semantics = records.get("GEMV_SCALED_SEMANTICS", [])

    out = [
        "# FP32 per-row scale GEMV reference — Ares native macOS/arm64",
        "",
        f"- Raw log: `{log}`",
        f"- Log SHA-256: `{log_hash}`",
        f"- ROM SHA-256: `{rom_hash}`",
        f"- ROM record: `{','.join(starts[0])}`",
        f"- Complete marker: {'present' if complete else '**missing**'}; Ares cache/memory warnings: {warnings}",
        f"- Scaled records: {len(correctness)} shape/sample correctness records; dot mismatches CPU INT4/RSP INT4/RSP INT8 = {mismatch_totals[0]}/{mismatch_totals[1]}/{mismatch_totals[2]}; CPU/RSP INT4 output-checksum mismatches = {checksum_mismatches}.",
        f"- RNE tie semantics: {rne_mismatches} mismatches across {rne_cases} explicit positive/negative tie cases.",
        "",
        "The recorded ticks are N64 guest CP0 Count measurements under Ares v148, not physical N64 calibration.",
        "",
        "## Arithmetic contract",
        "",
    ]
    if scale_semantics:
        out.append(f"`T64BENCH,GEMV_SCALED_SEMANTICS,{','.join(scale_semantics[0])}`")
    out.extend(
        [
            "",
            "The fixture uses deterministic synthetic weights and activations. Activation inputs lie exactly on the 1/128 grid, so this gate isolates per-row weight quantization; it does not estimate trained-model quality or activation quantization loss. Its synthetic row scales are powers of two (0.25, 0.5, or 1), so the very small measured FP32 arithmetic error is especially favorable and should not be generalized to arbitrary model scales. All-zero weight rows use scale 1 and zero quantized weights. The activation all-zero sample produces bias-only output.",
            "",
            "## Five-sample median timing",
            "",
            "Each path reports activation preparation, dot or RSP command/synchronization, separately timed RSP dot-buffer cache-alias invalidation calls, the FP32 scale/bias epilogue loop, a separate FNV checksum scan that consumes every output, and direct complete-path time. The epilogue loop includes dot/scale/bias loads, integer-to-float conversion, ordered FP32 multiply/add operations, and output stores; it is not arithmetic latency alone. The RSP command interval contains block submission and wait; the invalidation column sums calls before and after it. These dot buffers come from malloc_uncached and the CPU reads their uncached aliases, so this capture does not establish the invalidations as required deployed coherency work. CPU command and invalidation fields are zero. INT8 weights are stored as INT8 fixtures and widened to INT16 for the current RSP kernel; that control does not yet represent a final compact deployed layout.",
            "",
            "| Shape | Path | Activation prep | Dot | RSP command + sync | RSP dot-buffer invalidation calls | FP32 scale/bias epilogue loop | FNV output consume | Complete path |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )

    ticks_per_ms = ticks_per_second / 1000.0
    for shape in shapes:
        values = metadata_by_shape[shape]
        label = f"{values['rows']:,} × {values['k']}"
        for path in ("cpu_i4", "rsp_i4", "rsp_i8"):
            samples = timings.get((shape, path), [])
            if not samples:
                continue
            medians = [median([sample[i] for sample in samples]) for i in range(7)]
            out.append(
                f"| {label} | {path} | "
                + " | ".join(f"{value:,} ({value / ticks_per_ms:.3f} ms)" for value in medians)
                + " |"
            )
    rsp_ratios = []
    for shape in shapes:
        i4 = timings.get((shape, "rsp_i4"), [])
        i8 = timings.get((shape, "rsp_i8"), [])
        if i4 and i8:
            ratio = median([sample[6] for sample in i4]) / median(
                [sample[6] for sample in i8]
            )
            rsp_ratios.append(f"{shape}: {ratio:.2f}×")
    if rsp_ratios:
        out.extend(
            [
                "",
                "Ares RSP complete-path INT4/INT8 ratios: " + "; ".join(rsp_ratios) + ".",
            ]
        )

    out.extend(
        [
            "",
            "## Quantized-dot accuracy",
            "",
            "The raw log records maximum absolute output errors in micro-units (1 micro-unit = 1e-6 output units); this table converts them back to output units and takes the maximum across all samples. FP32 arithmetic error compares the deployed ordered FP32 epilogue with a double-precision evaluation of the same quantized dot and stored FP32 scales/bias. Quantization error compares that high-precision quantized result with the original synthetic FP32-weight dot.",
            "",
            "| Shape | FP32 arithmetic INT4 | Weight quantization INT4 | FP32 arithmetic INT8 | Weight quantization INT8 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for shape in shapes:
        values = metadata_by_shape[shape]
        errors = max_accuracy[shape]
        out.append(
            f"| {values['rows']:,} × {values['k']} | "
            f"{errors[0] / 1_000_000:.6f} | {errors[1] / 1_000_000:.6f} | "
            f"{errors[2] / 1_000_000:.6f} | {errors[3] / 1_000_000:.6f} |"
        )

    out.extend(
        [
            "",
            "## Weight and scale footprint",
            "",
            "| Shape | INT4 packed weights | INT4 FP32 row scales | INT8 source weights | INT8 expanded RSP weights | INT8 FP32 row scales | Zero rows | INT4 ties | INT8 ties | Scaled fixture buffer payload |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for shape in shapes:
        values = metadata_by_shape[shape]
        count = values["rows"] * values["k"]
        fixture_bytes = (
            count * 4
            + values["k"] * 4
            + values["rows"] * 6 * 4
            + count // 2
            + count
            + count * 2
            + values["k"]
            + values["k"] * 2
            + values["rows"] * 5 * 4
        )
        out.append(
            f"| {values['rows']:,} × {values['k']} | "
            f"{values['i4_weight_bytes']:,} B | {values['i4_scale_bytes']:,} B | "
            f"{values['i8_source_bytes']:,} B | {values['i8_rsp_expanded_bytes']:,} B | "
            f"{values['i8_scale_bytes']:,} B | {values['zero_weight_rows']} | "
            f"{values['i4_quant_ties']:,} | {values['i8_quant_ties']:,} | "
            f"{fixture_bytes:,} B |"
        )
    out.extend(
        [
            "",
            "Weight quantization/packing/widening setup took "
            + " / ".join(
                f"{metadata_by_shape[shape]['weight_setup_ticks']:,} guest ticks for {shape}"
                for shape in shapes
            )
            + "; it is one-time fixture initialization, not included in the per-token path timings.",
            "The scaled fixture buffer payload is the sum of the arrays directly allocated by this benchmark shape. It excludes persistent ROM/BSS, allocator overhead, and libdragon heap reserves, so it is not a process-wide peak-RDRAM measurement.",
            "",
            "## Limits and next gate",
            "",
            "- This is a two-shape scaled GEMV reference, not a complete SwiGLU block. It excludes SiLU, gate multiplication, down-projection requantization, and model-state movement.",
            "- The FP32 epilogue-loop column includes operand loads, conversion, arithmetic, and output stores; the FNV checksum scan is separate. The direct complete path includes both and the timed RSP alias-invalidation calls. Since the dot buffers are uncached and consumed through uncached aliases, do not count those calls as proven necessary handoff cost. This isolated GEMV does not predict what a full-block consumer can fuse or remove. Consider a fixed-point/RSP epilogue only if the measured removable CPU work remains material in a complete block.",
            "- Quantization error is from deterministic synthetic values, not trained weights or a matched miniature. Keep architecture/runtime selection open.",
            "- Physical N64+Expansion Pak+SummerCart64 calibration is still required to convert these Ares counters into hardware throughput claims.",
            "",
            "## Reproduce the report",
            "",
            "```sh",
            "python3 benchmarks/n64/summarize_gemv_scaled.py \\",
            f"  {log} \\",
            f"  --rom {rom} \\",
            "  --output <report-path>.md",
            "```",
            "",
        ]
    )
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--rom", type=Path, required=True, help="ROM used to create the log")
    parser.add_argument("--output", type=Path, help="write Markdown here instead of stdout")
    args = parser.parse_args()
    report = make_report(args.log, args.rom)
    if args.output:
        args.output.write_text(report)
    else:
        print(report)


if __name__ == "__main__":
    main()
