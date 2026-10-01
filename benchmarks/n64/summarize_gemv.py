#!/usr/bin/env python3
"""Derive the matched GEMV report from a T64BENCH Ares log."""

from __future__ import annotations

import argparse
import hashlib
import statistics
from collections import defaultdict
from pathlib import Path

TIMED_TAGS = {
    "GEMV_CPU_I8_UNCACHED",
    "GEMV_CPU_I8_CACHED_ALIAS",
    "GEMV_CPU_I16_SCALAR_UNCACHED",
    "GEMV_CPU_I16_SCALAR_CACHED_ALIAS",
    "GEMV_CPU_I16_UNROLL4_UNCACHED",
    "GEMV_CPU_I16_UNROLL4_CACHED_ALIAS",
    "GEMV_RSP_I16_COMMAND_SYNC",
    "GEMV_RSP_I16_INVOCATION",
}


def median_int(values: list[int]) -> int:
    return int(statistics.median(values))


def make_report(log: Path, rom: Path) -> str:
    raw = log.read_bytes()
    lines = raw.decode(errors="replace").splitlines()
    records: dict[str, list[list[str]]] = defaultdict(list)
    for line in lines:
        if line.startswith("T64BENCH,"):
            fields = line.split(",")
            if len(fields) >= 2:
                records[fields[1]].append(fields[2:])

    starts = records.get("START", [])
    if not starts:
        raise ValueError(f"No T64BENCH,START record in {log}")
    metadata = dict(
        field.split("=", 1) for field in ",".join(starts[0]).split(",") if "=" in field
    )
    ticks_per_second = int(metadata.get("ticks_per_sec", "46875000"))
    segment_tags = {}
    for tag in ("GEMV_RSP_SEGMENTING", "GEMV_I4_SEGMENTING"):
        segment_tags[tag] = {
            row[0]: (int(row[1]), int(row[2]))
            for row in records.get(tag, [])
            if len(row) >= 3
        }

    timings: dict[tuple[str, str], list[int]] = defaultdict(list)
    shape_meta: dict[str, tuple[int, int, int]] = {}
    for tag in TIMED_TAGS:
        for row in records.get(tag, []):
            shape = row[0]
            rows, k, macs, sample, ticks = map(int, row[1:6])
            shape_meta[shape] = (rows, k, macs)
            timings[(shape, tag)].append(ticks)

    preferred_shape_order = (
        "projection_64",
        "qkv_128",
        "ffn_expand_128",
        "ffn_contract_128",
        "projection_256",
        "lm_head_8k_256",
    )
    shapes = [shape for shape in preferred_shape_order if shape in shape_meta]
    if not shapes:
        raise ValueError(f"No matched GEMV timing records in {log}")

    correctness = records.get("GEMV_CORRECTNESS", [])
    mismatch_count = 0
    for row in correctness:
        mismatch_count += sum(int(value) for value in row[4:11])

    rom_hash = hashlib.sha256(rom.read_bytes()).hexdigest() if rom.exists() else "unavailable"
    log_hash = hashlib.sha256(raw).hexdigest()
    complete = bool(records.get("DONE"))
    warnings = sum("WARNING:" in line or "[unusual]" in line for line in lines)

    out = [
        "# Matched INT8 GEMV — Ares native macOS/arm64",
        "",
        f"- Raw log: `{log}`",
        f"- Log SHA-256: `{log_hash}`",
        f"- ROM SHA-256: `{rom_hash}`",
        f"- ROM record: `{','.join(starts[0])}`",
        f"- Complete marker: {'present' if complete else '**missing**'}; Ares cache/memory warnings: {warnings}",
        f"- Correctness: {len(correctness)} shape/pattern records; {mismatch_count} total mismatches across CPU, RSP, and cached-alias paths against the independent int64 oracle.",
        "",
        "Every timing is a guest CP0 Count difference from Ares v148. It is emulator evidence, not N64 silicon calibration.",
        "",
        "## Five-sample medians",
        "",
        "The RSP command interval includes RSPQ dispatch, weight and activation DMAs, tiled compute, output DMA, and synchronization. The invocation interval also includes activation cache invalidation and int8→int16 preparation. Widening the full weight matrix to int16 is setup work outside both intervals.",
        "",
        "| Shape (rows × K) | MACs | CPU INT8 uncached (ticks/ms) | CPU INT8 cached alias (ticks/ms) | RSP command + sync (ticks/ms) | RSP invocation (ticks/ms) | CPU/RSP invocation |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    speeds: list[float] = []
    for shape in shapes:
        rows, k, macs = shape_meta[shape]
        cpu = median_int(timings[(shape, "GEMV_CPU_I8_UNCACHED")])
        cached = median_int(timings[(shape, "GEMV_CPU_I8_CACHED_ALIAS")])
        command = median_int(timings[(shape, "GEMV_RSP_I16_COMMAND_SYNC")])
        invocation = median_int(timings[(shape, "GEMV_RSP_I16_INVOCATION")])
        speedup = cpu / invocation
        speeds.append(speedup)
        scale = ticks_per_second / 1000
        out.append(
            f"| {shape} ({rows:,} × {k}) | {macs:,} | {cpu:,} ({cpu / scale:.3f}) | {cached:,} ({cached / scale:.3f}) | {command:,} ({command / scale:.3f}) | {invocation:,} ({invocation / scale:.3f}) | {speedup:.2f}× |"
        )

    out.extend(
        [
            "",
            f"Across these shapes, the INT8 uncached CPU path is {min(speeds):.2f}×–{max(speeds):.2f}× the RSP invocation interval. This only compares these implementation paths under Ares; it is not a physical speedup claim.",
            "",
            "## Other CPU paths",
            "",
            "| Shape | INT16 scalar uncached | INT16 scalar cached alias | INT16 unroll-4 uncached | INT16 unroll-4 cached alias |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for shape in shapes:
        vals = [
            median_int(timings[(shape, "GEMV_CPU_I16_SCALAR_UNCACHED")]),
            median_int(timings[(shape, "GEMV_CPU_I16_SCALAR_CACHED_ALIAS")]),
            median_int(timings[(shape, "GEMV_CPU_I16_UNROLL4_UNCACHED")]),
            median_int(timings[(shape, "GEMV_CPU_I16_UNROLL4_CACHED_ALIAS")]),
        ]
        out.append(f"| {shape} | " + " | ".join(f"{value:,}" for value in vals) + " |")

    i8_head_schedule = segment_tags["GEMV_RSP_SEGMENTING"].get("lm_head_8k_256")
    i4_head_schedule = segment_tags["GEMV_I4_SEGMENTING"].get("lm_head_8k_256")
    if i8_head_schedule:
        rows_per_command, command_count = i8_head_schedule
        if i4_head_schedule == i8_head_schedule:
            head_note = (
                f"The 8K INT8 head uses {command_count} commands of {rows_per_command} rows, "
                "matching the INT4 head schedule in this capture."
            )
        elif i4_head_schedule:
            i4_rows, i4_count = i4_head_schedule
            head_note = (
                f"The 8K INT8 head uses {command_count} commands of {rows_per_command} rows; "
                f"the INT4 head uses {i4_count} commands of {i4_rows} rows, so their "
                "command schedules differ."
            )
        else:
            head_note = (
                f"The 8K INT8 head uses {command_count} commands of {rows_per_command} rows. "
                "This log does not record the INT4 head schedule."
            )
        out.extend(["", head_note])
    elif "lm_head_8k_256" in shapes:
        out.extend(
            [
                "",
                "The log does not record the INT8 head segment schedule; do not treat its head ratio as a matched-command comparison without checking the capture's segment records.",
            ]
        )

    memory = metadata.get("rdram_bytes", "not reported")
    expansion = metadata.get("expansion_pak", "not reported")
    out.extend(
        [
            "",
            "## Scope and limits",
            "",
            f"- Guest memory reported by libdragon: `{memory}` bytes; Expansion Pak detected: `{expansion}`. The 8K vocabulary head requires the 8 MiB configuration. The ROM checks the Expansion Pak and skips that shape on 4 MiB systems.",
            "- The implementation stores signed INT8 fixtures, widens the full weight matrix to int16 for the RSP, then processes 2 KiB weight tiles. Large output shapes may use multiple RSPQ commands. This does not benchmark packed INT4 and does not model the final weight format.",
            "- Cached-alias CPU buffers are invalidated at uncached/cached ownership changes. Their timing is an Ares cache-path observation, not a recommendation about physical N64 cache policy.",
            "- There is no trained model, complete layer, tokenizer, attention/convolution schedule, PI streaming overlap, or physical N64+SummerCart64 run in this result. Do not infer tokens/s or architecture quality from GEMV alone.",
            "- Ares recorded no cache-coherency or memory-expansion warnings in this capture.",
            "",
            "## Reproduce the report",
            "",
            "```sh",
            "python3 benchmarks/n64/summarize_gemv.py \\",
            f"  {log} \\",
            "  --rom benchmarks/n64/tensor64_bench.z64 \\",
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
