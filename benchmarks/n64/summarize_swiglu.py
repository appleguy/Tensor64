#!/usr/bin/env python3
"""Summarize the width-128 SwiGLU RSP benchmark capture."""

from __future__ import annotations

import argparse
import hashlib
import statistics
import struct
from collections import defaultdict
from pathlib import Path


TIMING_FIELDS = (
    "Input prep", "Gate command + wait", "Gate FP32 epilogue loop",
    "Up command + wait", "Up FP32 epilogue loop", "SiLU + product",
    "Intermediate max + INT8 requant", "Down command + wait",
    "Down FP32 epilogue loop", "Final output consume", "Complete block",
)
ACCURACY_FIELDS = (
    "Gate weight quant", "Up weight quant", "Gate FP32 arithmetic",
    "Up FP32 arithmetic", "SiLU/product FP32", "Intermediate INT8 quant",
    "Down weight quant", "Down FP32 arithmetic", "Complete output vs FP64",
)


def median(values: list[int]) -> int:
    return int(statistics.median(values))


def key_values(fields: list[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for field in fields:
        if "=" in field:
            key, value = field.split("=", 1)
            result[key] = value
    return result


def bits_to_float(value: str) -> float:
    return struct.unpack(">f", int(value, 16).to_bytes(4, "big"))[0]


def make_report(log: Path, rom: Path) -> str:
    raw = log.read_bytes()
    lines = raw.decode(errors="replace").splitlines()
    records: dict[str, list[list[str]]] = defaultdict(list)
    for line in lines:
        marker = line.find("T64BENCH,")
        if marker >= 0:
            fields = line[marker:].split(",")
            if len(fields) >= 2:
                records[fields[1]].append(fields[2:])

    starts = records.get("START", [])
    if not starts:
        raise ValueError(f"No T64BENCH,START record in {log}")
    start = key_values(starts[0])
    ticks_per_second = int(start.get("ticks_per_sec", "46875000"))
    metadata_rows = records.get("SWIGLU_META", [])
    if not metadata_rows:
        raise ValueError(f"No T64BENCH,SWIGLU_META record in {log}")
    metadata = key_values(metadata_rows[0])
    memory_rows = records.get("SWIGLU_MEMORY", [])
    memory = key_values(memory_rows[0]) if memory_rows else {}
    semantics = records.get("SWIGLU_SEMANTICS", [])

    timings: dict[str, list[tuple[int, ...]]] = defaultdict(list)
    for row in records.get("SWIGLU_TIMING", []):
        if len(row) >= 14:
            timings[row[0]].append(tuple(map(int, row[2:13])))

    correctness = records.get("SWIGLU_CORRECTNESS", [])
    mismatch = [0, 0, 0]
    max_dot_error = [0, 0, 0]
    for row in correctness:
        if len(row) >= 8:
            for index in range(3):
                mismatch[index] += int(row[index + 2])
                max_dot_error[index] = max(max_dot_error[index], int(row[index + 5]))

    accuracy: dict[str, list[int]] = defaultdict(lambda: [0] * len(ACCURACY_FIELDS))
    for row in records.get("SWIGLU_ACCURACY", []):
        if len(row) >= 11:
            for index in range(len(ACCURACY_FIELDS)):
                accuracy[row[0]][index] = max(
                    accuracy[row[0]][index], int(row[index + 2])
                )

    intermediate: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in records.get("SWIGLU_INTERMEDIATE", []):
        if len(row) >= 8:
            intermediate[row[0]].append(key_values(row[2:]))
    rne = records.get("SWIGLU_RNE_CHECK", [])
    rne_mismatches = sum(int(row[0]) for row in rne if len(row) >= 2)
    rne_cases = sum(int(row[1]) for row in rne if len(row) >= 2)
    complete = bool(records.get("DONE"))
    warnings = sum("WARNING:" in line or "[unusual]" in line for line in lines)
    ticks_per_ms = ticks_per_second / 1000.0
    rom_hash = hashlib.sha256(rom.read_bytes()).hexdigest() if rom.exists() else "unavailable"
    log_hash = hashlib.sha256(raw).hexdigest()

    out = [
        "# Width-128 SwiGLU block reference — Ares native macOS/arm64",
        "",
        f"- Raw log: {log}",
        f"- Log SHA-256: {log_hash}",
        f"- ROM SHA-256: {rom_hash}",
        f"- ROM record: {','.join(starts[0])}",
        f"- Complete marker: {'present' if complete else '**missing**'}; Ares cache/memory warnings: {warnings}",
        f"- Correctness: {len(correctness)} path/sample records; gate/up/down dot mismatches = {mismatch[0]}/{mismatch[1]}/{mismatch[2]}; max dot errors = {max_dot_error[0]}/{max_dot_error[1]}/{max_dot_error[2]}.",
        f"- Ties-to-even: {rne_mismatches} mismatches across {rne_cases} explicit positive/negative cases.",
        "",
        "Ticks are N64 guest CP0 Count measurements under Ares v148, not physical N64 calibration.",
        "",
        "## Arithmetic contract",
        "",
    ]
    if semantics:
        out.append("T64BENCH,SWIGLU_SEMANTICS," + ",".join(semantics[0]))
    out.extend(
        [
            "",
            "The block is width 128 → hidden width 512 → width 128. Gate/up use the same signed INT8 input at scale 1/128. Weights use symmetric per-row INT4 (max_abs/7, clamp −7…7) or INT8 (max_abs/127, clamp −127…127), ties-to-even; all-zero rows use scale 1. The CPU applies ordered FP32 row-scale epilogues, then the implemented activation sequence is sigmoid_f32=1/(1+expf(-gate)), silu_f32=gate*sigmoid_f32, product_f32=silu_f32*up_f32. It discovers max_abs(product_f32)/127 for that sample (or scale 1 if zero), requantizes to signed INT8 with ties-to-even and clamp −127…127, then sends the hidden vector to the RSP down projection.",
            "",
            "Weights and inputs are deterministic synthetic values. The input lies exactly on the 1/128 grid, so initial input quantization is exact; intermediate values are produced by the block and requantized per sample. The synthetic weights are generated as integer steps divided by 127 and multiplied by a row peak, making INT8 reconstruction nearly exact by construction. The near-zero INT8 weight-error entries are therefore not representative evidence for trained FP32 weights. This is an explicit reference contract, not a final SiLU/intermediate format or a model-quality result.",
            "",
            "## Five-sample median timing",
            "",
            "The complete interval includes input preparation, three RSP block submissions and waits, three CPU FP32 epilogue loops, SiLU/product, max-abs discovery and intermediate requantization, and an FNV scan of every final output. Each epilogue loop includes dot/scale/bias loads, conversion, arithmetic, and output stores. Uncached dot/activation buffers are passed to the RSP and read through uncached aliases, so no cache-alias invalidation is timed. Weight quantization/packing and command construction are one-time setup and excluded from per-sample timing.",
            "",
            "| Component | RSP INT4 | Widened INT8 RSP |",
            "|---|---:|---:|",
        ]
    )
    medians: dict[str, list[int]] = {}
    for path in ("rsp_i4", "rsp_i8"):
        samples = timings.get(path, [])
        if not samples:
            continue
        medians[path] = [
            median([sample[index] for sample in samples])
            for index in range(len(TIMING_FIELDS))
        ]
    if "rsp_i4" in medians and "rsp_i8" in medians:
        for index, field in enumerate(TIMING_FIELDS):
            i4_value = medians["rsp_i4"][index]
            i8_value = medians["rsp_i8"][index]
            out.append(
                f"| {field} | {i4_value:,} ({i4_value / ticks_per_ms:.3f} ms) | "
                f"{i8_value:,} ({i8_value / ticks_per_ms:.3f} ms) |"
            )
    if "rsp_i4" in medians and "rsp_i8" in medians:
        i4 = medians["rsp_i4"]
        i8 = medians["rsp_i8"]
        i4_epilogue = i4[2] + i4[4] + i4[8]
        i8_epilogue = i8[2] + i8[4] + i8[8]
        out.extend(
            [
                "",
                f"RSP INT4/INT8 complete-path ratio: {i4[10] / i8[10]:.2f}×.",
                f"The three FP32 epilogue loops account for {i4_epilogue:,}/{i4[10]:,} INT4 ticks ({i4_epilogue / i4[10]:.2%}) and {i8_epilogue:,}/{i8[10]:,} widened-INT8 ticks ({i8_epilogue / i8[10]:.2%}). If they vanished at zero replacement cost, isolated-path ceilings would be {i4[10] / (i4[10] - i4_epilogue):.3f}× and {i8[10] / (i8[10] - i8_epilogue):.3f}× speedup. These are optimistic arithmetic on measured medians, not predicted gains from an RSP replacement.",
                f"SiLU/product plus dynamic max/requantization takes {i4[5] + i4[6]:,}/{i4[10]:,} INT4 ticks ({(i4[5] + i4[6]) / i4[10]:.2%}) and {i8[5] + i8[6]:,}/{i8[10]:,} widened-INT8 ticks ({(i8[5] + i8[6]) / i8[10]:.2%}). If the epilogues plus these stages all vanished at zero replacement cost, isolated-path ceilings would be {i4[10] / (i4[10] - i4_epilogue - i4[5] - i4[6]):.3f}× and {i8[10] / (i8[10] - i8_epilogue - i8[5] - i8[6]):.3f}×. This is a different, much larger optimization boundary with new numerical and handoff costs; it is not an expected gain.",
            ]
        )

    out.extend(
        [
            "",
            "## Accuracy and quantization",
            "",
            "The raw log stores maximum absolute errors in micro-units (1 micro-unit = 1e-6 output units); this table converts them to output units and takes the maximum across samples. A displayed 0.000000 means the error is below about 0.5e-6, not that it is exactly zero. Gate/up weight errors compare quantized linear results with source FP32 matrices in FP64. FP32 epilogue errors compare the ordered result with an FP64 evaluation of the same integer dot/scales/bias. SiLU/product error compares the implemented FP32 operation sequence with a double evaluation on FP32 projection outputs. Intermediate error compares dequantized INT8 hidden values with the FP32 product. Down weight error holds that dequantized hidden vector fixed. Complete output error compares with the entire source-FP32-weight block in FP64. These are distinct comparisons with different quantities held fixed; their maxima cannot be summed into a causal error budget.",
            "",
            "| Path | " + " | ".join(ACCURACY_FIELDS) + " |",
            "|" + "---|" * (len(ACCURACY_FIELDS) + 1),
        ]
    )
    for path in ("rsp_i4", "rsp_i8"):
        values = accuracy.get(path)
        if values:
            out.append(
                f"| {path} | "
                + " | ".join(f"{value / 1_000_000:.6f}" for value in values)
                + " |"
            )

    out.extend(
        [
            "",
            "## Intermediate scale and memory",
            "",
            "| Path | Intermediate scale min–max | Product max-abs min–max | RNE ties | Clipped | Zero vectors |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for path in ("rsp_i4", "rsp_i8"):
        rows = intermediate.get(path, [])
        if rows:
            scales = [bits_to_float(row["scale"]) for row in rows]
            maximums = [bits_to_float(row["max_abs"]) for row in rows]
            out.append(
                f"| {path} | {min(scales):.7g}–{max(scales):.7g} | "
                f"{min(maximums):.7g}–{max(maximums):.7g} | "
                f"{sum(int(row['ties']) for row in rows)} | "
                f"{sum(int(row['clipped']) for row in rows)} | "
                f"{sum(int(row['zero']) for row in rows)} |"
            )

    if metadata and memory:
        out.extend(
            [
                "",
                f"Resident weight/scale/bias payload if only one representation is retained: INT4 {int(metadata['i4_weight_bytes']) + int(metadata['i4_scale_bytes']) + int(metadata['bias_bytes']):,} B; compact INT8 source {int(metadata['i8_source_bytes']) + int(metadata['i8_scale_bytes']) + int(metadata['bias_bytes']):,} B; widened INT8 RSP {int(metadata['i8_rsp_expanded_bytes']) + int(metadata['i8_scale_bytes']) + int(metadata['bias_bytes']):,} B. The benchmark allocates both INT4 and INT8 forms simultaneously.",
                f"newlib mallinfo after both paths and command buffers were allocated: heap arena {int(memory['heap_arena_after']):,} B; live allocator use {int(memory['heap_used_after']):,} B (increase from before block {int(memory['heap_live_delta']):,} B); free chunks within that arena {int(memory['heap_free_after']):,} B. The live delta includes both representations, reference/work buffers, and command allocations; it is not one-path deployment memory or process-wide peak RDRAM. Configured RDRAM: {int(start.get('rdram_bytes', '0')):,} B.",
                f"Weight generation/quantization/packing took {int(metadata['weight_setup_ticks']):,} guest ticks; RSP command construction took {int(metadata['command_build_ticks']):,}. Both are reported separately and excluded from per-sample timing.",
            ]
        )

    out.extend(
        [
            "",
            "## Limits and next gate",
            "",
            "- INT8 source weights are widened to INT16 for the current RSP kernel; this does not measure compact INT8 deployment performance.",
            "- SiLU and per-token max-abs scaling are CPU reference operations; alternate approximations and intermediate formats may change both quality and timing.",
            "- The five samples are four related grid-aligned inputs plus a zero-input case; biases make the zero-input case produce a nonzero hidden vector. No intermediate zero-vector, clipping, or tie case occurred in this capture.",
            "- The next quality/performance gate should use matched-miniature weights and activation traces, repeated measurements on the same inputs, and explicit range/tie/zero edge fixtures. Keep the present FP32 path as the baseline.",
            "- Synthetic weights do not establish language quality or matched-miniature results.",
            "- Physical N64+Expansion Pak+SummerCart64 measurements are required before converting Ares ratios into hardware performance claims.",
            "",
            "Reproduce with: python3 benchmarks/n64/summarize_swiglu.py LOG --rom ROM --output REPORT.md",
            "",
        ]
    )
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--rom", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = make_report(args.log, args.rom)
    if args.output:
        args.output.write_text(report)
    else:
        print(report)


if __name__ == "__main__":
    main()
