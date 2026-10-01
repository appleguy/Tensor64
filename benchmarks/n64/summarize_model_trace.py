#!/usr/bin/env python3
"""Summarize the Ares capture of trained miniature FFN traces."""

from __future__ import annotations

import argparse
import hashlib
import math
import shlex
import statistics
from collections import defaultdict
from pathlib import Path


VARIANTS = {0: "Dense GQA", 1: "Short-convolution + periodic GQA"}
BITS = {4: "INT4", 8: "Widened INT8"}
TIMING_FIELDS = (
    (6, "Input widening"),
    (7, "Gate RSP command + wait"),
    (8, "Gate FP32 epilogue"),
    (9, "Up RSP command + wait"),
    (10, "Up FP32 epilogue"),
    (11, "SiLU + product"),
    (12, "Intermediate quantization"),
    (13, "Down RSP command + wait"),
    (14, "Down FP32 epilogue"),
    (15, "Output checksum"),
    (16, "Complete FFN block"),
)


def key_values(fields: list[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for field in fields:
        if "=" in field:
            key, value = field.split("=", 1)
            result[key] = value
    return result


def percentile(values: list[int], percentile_value: float) -> int:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(percentile_value * len(ordered)) - 1)]


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def read_records(log: Path) -> tuple[list[str], dict[str, list[list[str]]]]:
    raw = log.read_bytes()
    records: dict[str, list[list[str]]] = defaultdict(list)
    lines = raw.decode(errors="replace").splitlines()
    for line in lines:
        marker = line.find("T64BENCH,")
        if marker < 0:
            continue
        fields = line[marker:].split(",")
        if len(fields) >= 2:
            records[fields[1]].append(fields[2:])
    return lines, records


def make_report(
    log: Path,
    rom: Path,
    trace_asset: Path | None,
    launch_settings: list[str],
) -> str:
    lines, records = read_records(log)
    starts = records.get("START", [])
    if not starts:
        raise ValueError(f"No T64BENCH,START record in {log}")
    start = key_values(starts[0])
    trace_starts = records.get("MODEL_TRACE_START", [])
    if not trace_starts:
        raise ValueError(f"No T64BENCH,MODEL_TRACE_START record in {log}")
    trace_start = key_values(trace_starts[0])
    done_rows = records.get("MODEL_TRACE_DONE", [])
    done = done_rows[-1] if done_rows else []

    timings: dict[tuple[int, int], list[list[int]]] = defaultdict(list)
    for row in records.get("MODEL_TRACE_TIMING", []):
        if len(row) >= 17:
            variant, seed, layer, block, position, bits = map(int, row[:6])
            numeric = list(map(int, row[6:17]))
            timings[(variant, bits)].append(numeric)

    correctness = records.get("MODEL_TRACE_CORRECT", [])
    total_dot_mismatches = 0
    max_reported_dot_error = 0
    for row in correctness:
        if len(row) >= 10:
            total_dot_mismatches += sum(map(int, row[6:9]))
            max_reported_dot_error = max(max_reported_dot_error, int(row[9]))

    edge_rows = records.get("MODEL_TRACE_EDGE", [])
    edge = key_values(edge_rows[-1]) if edge_rows else {}
    edge_status = edge.get("result", "MISSING")

    accuracy: dict[tuple[int, int], list[list[int]]] = defaultdict(list)
    activation_edges: dict[tuple[int, int], list[int]] = defaultdict(lambda: [0, 0, 0, 0])
    for row in records.get("MODEL_TRACE_ACCURACY", []):
        if len(row) >= 16:
            variant, seed, layer, block, position, bits = map(int, row[:6])
            values = list(map(int, row[6:10]))
            accuracy[(variant, bits)].append(values)
            edges = activation_edges[(variant, bits)]
            edges[0] += int(row[12])
            edges[1] += int(row[13])
            edges[2] += int(row[14])
            edges[3] += int(row[15])

    memory: dict[int, list[list[int]]] = defaultdict(list)
    for row in records.get("MODEL_TRACE_MEMORY", []):
        if len(row) >= 11:
            variant, seed, layer, bits = map(int, row[:4])
            memory[bits].append(list(map(int, row[4:11])))

    stages: dict[int, list[list[int]]] = defaultdict(list)
    for row in records.get("MODEL_TRACE_STAGE", []):
        if len(row) >= 11:
            variant, seed, layer, bits = map(int, row[:4])
            stages[bits].append(list(map(int, row[4:11])))

    timings_all = [item for values in timings.values() for item in values]
    warnings = sum(
        "WARNING:" in line or "[unusual]" in line for line in lines
    )
    ticks_per_second = int(start.get("ticks_per_sec", "46875000"))
    ticks_per_ms = ticks_per_second / 1000.0
    rom_hash = digest(rom) if rom.exists() else "unavailable"
    log_hash = digest(log)
    trace_hash = digest(trace_asset) if trace_asset and trace_asset.exists() else "unavailable"
    asset_bytes = int(trace_start.get("file_bytes", "0"))

    expected_records = (
        int(trace_start.get("models", "0"))
        * int(trace_start.get("layers", "0"))
        * 2
        * int(trace_start.get("traces_per_layer", "0"))
    )
    actual_count = int(done[0]) if len(done) >= 1 else len(timings_all)
    file_pos = int(done[2]) if len(done) >= 3 else 0
    file_size = int(done[3]) if len(done) >= 4 else asset_bytes
    complete = (
        bool(records.get("DONE"))
        and len(done) >= 4
        and actual_count == expected_records
        and file_pos == file_size == asset_bytes
    )
    reproduce = [
        "python3",
        "benchmarks/n64/summarize_model_trace.py",
        str(log),
        "--rom",
        str(rom),
    ]
    if trace_asset:
        reproduce.extend(("--trace-asset", str(trace_asset)))
    for setting in launch_settings:
        reproduce.extend(("--launch-setting", setting))
    reproduce_command = " ".join(shlex.quote(part) for part in reproduce)

    out = [
        "# Trained miniature FFN trace benchmark — Ares native macOS/arm64",
        "",
        f"- Raw log: `{log}`",
        f"- Log SHA-256: `{log_hash}`",
        f"- ROM SHA-256: `{rom_hash}`",
        f"- Trace asset SHA-256: `{trace_hash}`",
        f"- ROM build: `{start.get('libdragon', 'unknown')}`, GCC `{start.get('gcc', 'unknown')}`",
        f"- RDRAM: {int(start.get('rdram_bytes', '0')):,} B; Expansion Pak: `{start.get('expansion_pak', 'unknown')}`",
        *([f"- Ares CLI overrides: {', '.join(f'`{setting}`' for setting in launch_settings)}"] if launch_settings else []),
        f"- Trace manifest SHA-256: `{trace_start.get('manifest', 'unknown')}`; tokenizer SHA-256: `{trace_start.get('tokenizer', 'unknown')}`",
        f"- Completion: {'present' if complete else '**missing**'}; expected/observed FFN trace records: {expected_records}/{actual_count}; weight file bytes read: {file_pos:,}/{file_size:,}; Ares unusual/warning records: {warnings}",
        f"- Exact dot checks: {len(correctness):,} records; total mismatches: {total_dot_mismatches:,}; largest summed per-matrix max error: {max_reported_dot_error:,}.",
        f"- Quantization edge fixtures: **{edge_status}**; explicit-scale cases/ties/clamps/mismatches: {edge.get('round_cases', '0')}/{edge.get('round_ties', '0')}/{edge.get('round_clips', '0')}/{edge.get('round_mismatches', '0')}; dynamic-scale ties/clamps/mismatches: {edge.get('dynamic_ties', '0')}/{edge.get('dynamic_clips', '0')}/{edge.get('dynamic_mismatches', '0')}; zero-vector ties/clamps/mismatches: {edge.get('zero_ties', '0')}/{edge.get('zero_clips', '0')}/{edge.get('zero_mismatches', '0')}.",
        "",
        "Ticks are guest CP0 Count values at the logged N64 clock under Ares v148. They are emulator measurements, not physical console calibration.",
        "",
        "## Matched validation traces",
        "",
        f"The export contains {int(trace_start.get('models', '0'))} checkpoints across the dense and short-convolution/periodic-GQA families, six layers per checkpoint, and {int(trace_start.get('traces_per_layer', '0'))} feed-forward input vectors per layer. It quantizes each layer's gate, up, and down matrices to INT4 and INT8. The FFN vectors come from {trace_start.get('traces_per_layer', '0')} positions sampled across full 128-token WikiText validation windows. This benchmark runs only the SwiGLU FFN block; it does not run attention, convolution, residual layers, the vocabulary head, or token generation.",
        "",
        "## Per-trace block latency",
        "",
        "Each timed block includes input widening, gate/up/down RSP submissions and waits, ordered CPU FP32 scale epilogues, SiLU/product, dynamic intermediate INT8 quantization, and consumption of every output through a checksum. Weight reads, INT8-to-INT16 expansion, and command construction are separately timed setup stages.",
        "",
        "| Model family | Format | Traces | Median block | p95 block | Median RSP commands (gate/up/down) | Median FP32 epilogues (gate/up/down) | Median SiLU + quantization |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for variant in sorted(VARIANTS):
        for bits in (4, 8):
            samples = timings.get((variant, bits), [])
            if not samples:
                continue
            med = [int(statistics.median([sample[i] for sample in samples])) for i in range(len(TIMING_FIELDS))]
            p95 = percentile([sample[10] for sample in samples], 0.95)
            med_ms = med[10] / ticks_per_ms
            p95_ms = p95 / ticks_per_ms
            rsp_commands = sum(med[i] for i in (1, 3, 7))
            epilogues = sum(med[i] for i in (2, 4, 8))
            nonlinear = med[5] + med[6]
            out.append(
                f"| {VARIANTS[variant]} | {BITS[bits]} | {len(samples)} | "
                f"{med[10]:,} ({med_ms:.3f} ms) | {p95:,} ({p95_ms:.3f} ms) | "
                f"{rsp_commands:,} ({rsp_commands / ticks_per_ms:.3f} ms) | "
                f"{epilogues:,} ({epilogues / ticks_per_ms:.3f} ms) | "
                f"{nonlinear:,} ({nonlinear / ticks_per_ms:.3f} ms) |"
            )

    out.extend(
        [
            "",
            "The INT8 RSP path widens signed INT8 weights to INT16 before execution. Its latency and memory are therefore a widened-INT8 reference, not a compact-INT8 kernel measurement.",
            "",
            "## Numerical agreement with the host reference",
            "",
            "The report values below are maximum absolute error and RMSE in output units. The host quantized reference uses the exported quantized weights, validation activations, and matched per-sample activation scale; the FP32 reference uses the source checkpoint weights.",
            "",
            "| Model family | Format | Records | Max absolute vs FP32 | Max RMSE vs FP32 | Max absolute vs quantized reference | Max RMSE vs quantized reference |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for variant in sorted(VARIANTS):
        for bits in (4, 8):
            samples = accuracy.get((variant, bits), [])
            if not samples:
                continue
            maxima = [max(sample[index] for sample in samples) / 1_000_000 for index in range(4)]
            out.append(
                f"| {VARIANTS[variant]} | {BITS[bits]} | {len(samples)} | "
                f"{maxima[0]:.6f} | {maxima[1]:.6f} | {maxima[2]:.6f} | {maxima[3]:.6f} |"
            )
    out.append("")
    out.append(
        "Host quantized agreement is a precision/reference check, not a user-quality score. It is distinct from the weight-only retention experiment, which dequantized quantized weights back to FP32 and evaluated language-model loss."
    )

    out.extend(
        [
            "",
            "## One-layer staging and working-set observations",
            "",
        "The ROM processes one layer and one weight format at a time. The file reader uses cached scratch buffers before copying packed INT4 data to uncached RSP source memory. `mallinfo` deltas therefore describe this benchmark's layer-level allocations and command blocks, not a resident whole-model footprint or process-wide peak RDRAM.",
            "",
        "| Format | Layer records | Median heap delta | Source weight bytes | FP32 scale bytes | Expanded INT16 bytes | Median ROM read ticks | Median copy ticks | Median INT8 expansion ticks | Median command-build ticks |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for bits in (4, 8):
        mem_rows = memory.get(bits, [])
        stage_rows = stages.get(bits, [])
        if not mem_rows or not stage_rows:
            continue
        mem_delta = int(statistics.median([row[2] for row in mem_rows]))
        source_bytes = int(statistics.median([row[4] for row in mem_rows]))
        scale_bytes = int(statistics.median([row[5] for row in mem_rows]))
        expanded_bytes = int(statistics.median([row[6] for row in mem_rows]))
        read_ticks = int(statistics.median([row[0] for row in stage_rows]))
        copy_ticks = int(statistics.median([row[1] for row in stage_rows]))
        expand_ticks = int(statistics.median([row[2] for row in stage_rows]))
        build_ticks = int(statistics.median([row[6] for row in stage_rows]))
        out.append(
            f"| {BITS[bits]} | {len(mem_rows)} | {mem_delta:,} B | "
            f"{source_bytes:,} B | {scale_bytes:,} B | {expanded_bytes:,} B | "
            f"{read_ticks:,} | {copy_ticks:,} | {expand_ticks:,} | {build_ticks:,} |"
        )

    out.extend(
        [
            "",
            "Across the captured traces, activation ties / intermediate ties / intermediate clips / zero vectors by family and format:",
            "",
        ]
    )
    for variant in sorted(VARIANTS):
        for bits in (4, 8):
            values = activation_edges.get((variant, bits), [0, 0, 0, 0])
            out.append(
                f"- {VARIANTS[variant]}, {BITS[bits]}: "
                f"{values[0]} / {values[1]} / {values[2]} / {values[3]}"
            )

    out.extend(
        [
            "",
            "## Limits and next gate",
            "",
            "- These traces represent WikiText validation feed-forward inputs at four positions in four evenly spaced windows; they do not cover prompt prefill or autoregressive token-by-token state.",
            "- Ares reads an embedded ROM asset. These timings do not measure SD-card, SummerCart64 SDRAM, USB, or physical PI-transfer costs.",
            "- INT8-to-INT16 expansion is part of setup; compact INT8 RSP execution remains unmeasured. Both paths build command blocks before the timed samples.",
            "- Traced matrix shapes cover only the three SwiGLU FFN projections. A complete decoder still needs attention or convolution kernels, embeddings/readout, normalization, residuals, full-model memory accounting, and per-token timing.",
            "- Explicit quantization fixtures exercise positive and negative ties, both rounding branches, INT8 endpoints and saturation, dynamic scale selection, and the all-zero fallback. They do not replace full-block boundary coverage for every deployment operation.",
            "- The next decision should use these traced costs together with one-format resident-memory measurements and physical N64+Expansion Pak+SummerCart64 calibration. Do not turn Ares timing into a physical tokens/second estimate.",
            "",
            f"Reproduce the report with: `{reproduce_command}`",
            "",
        ]
    )
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--rom", type=Path, required=True)
    parser.add_argument("--trace-asset", type=Path)
    parser.add_argument("--launch-setting", action="append", default=[],
        help="record an Ares CLI setting override used for the capture (repeatable)")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = make_report(args.log, args.rom, args.trace_asset, args.launch_setting)
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    else:
        print(report)


if __name__ == "__main__":
    main()
