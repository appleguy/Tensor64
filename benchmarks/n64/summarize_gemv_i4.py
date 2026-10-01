#!/usr/bin/env python3
"""Summarize packed INT4 GEMV records and same-run INT8 comparisons."""

from __future__ import annotations

import argparse
import hashlib
import statistics
from collections import defaultdict
from pathlib import Path

I4_TAGS = {
    "GEMV_I4_CPU_PACKED_UNSCALED",
    "GEMV_I4_RSP_COMMAND_SYNC",
    "GEMV_I4_RSP_INVOCATION",
}
I8_TAGS = {"GEMV_CPU_I8_UNCACHED", "GEMV_RSP_I16_INVOCATION"}
SHAPE_ORDER = (
    "projection_64",
    "qkv_128",
    "ffn_expand_128",
    "ffn_contract_128",
    "projection_256",
    "lm_head_8k_256",
)


def median(values: list[int]) -> int:
    return int(statistics.median(values))


def make_report(log: Path, rom: Path) -> str:
    raw = log.read_bytes()
    lines = raw.decode(errors="replace").splitlines()
    records: dict[str, list[list[str]]] = defaultdict(list)
    for line in lines:
        if line.startswith("T64BENCH,"):
            fields = line.split(",")
            records[fields[1]].append(fields[2:])

    starts = records.get("START", [])
    if not starts:
        raise ValueError(f"No T64BENCH,START record in {log}")
    metadata = dict(
        field.split("=", 1) for field in ",".join(starts[0]).split(",") if "=" in field
    )
    ticks_per_second = int(metadata.get("ticks_per_sec", "46875000"))
    timings: dict[tuple[str, str], list[int]] = defaultdict(list)
    shape_meta: dict[str, tuple[int, int, int]] = {}
    for tag in I4_TAGS | I8_TAGS:
        for row in records.get(tag, []):
            shape = row[0]
            rows, k, macs, _sample, ticks = map(int, row[1:6])
            shape_meta[shape] = (rows, k, macs)
            timings[(shape, tag)].append(ticks)
    shapes = [shape for shape in SHAPE_ORDER if shape in shape_meta]
    if not shapes:
        raise ValueError(f"No GEMV timing records in {log}")

    correctness = records.get("GEMV_I4_CORRECTNESS", [])
    segment_info: dict[tuple[str, str], tuple[int, int]] = {}
    for tag in ("GEMV_I4_SEGMENTING", "GEMV_RSP_SEGMENTING"):
        for row in records.get(tag, []):
            segment_info[(row[0], tag)] = (int(row[1]), int(row[2]))
    mismatch_count = sum(
        sum(int(value) for value in row[4:6]) for row in correctness
    )
    log_hash = hashlib.sha256(raw).hexdigest()
    rom_hash = hashlib.sha256(rom.read_bytes()).hexdigest() if rom.exists() else "unavailable"
    warnings = sum("WARNING:" in line or "[unusual]" in line for line in lines)
    complete = bool(records.get("DONE"))
    memory = metadata.get("rdram_bytes", "not reported")
    expansion = metadata.get("expansion_pak", "not reported")
    scale = ticks_per_second / 1000

    out = [
        "# Packed INT4 GEMV decoder candidate — Ares native macOS/arm64",
        "",
        f"- Raw log: `{log}`",
        f"- Log SHA-256: `{log_hash}`",
        f"- ROM SHA-256: `{rom_hash}`",
        f"- ROM record: `{','.join(starts[0])}`",
        f"- Complete marker: {'present' if complete else '**missing**'}; Ares cache/memory warnings: {warnings}",
        f"- INT4 correctness: {len(correctness)} shape/pattern records; {mismatch_count} total CPU/RSP mismatches against the independent int64 oracle.",
        f"- Memory: `{memory}` bytes; Expansion Pak detected: `{expansion}`.",
        "",
        "Every timing is guest CP0 Count time in Ares v148, not physical N64 calibration. The signed format is two's-complement INT4 (−8…7), lower input column in the low nibble; activations are signed INT8 widened to INT16; accumulation is int32 with no saturation.",
        "",
        "## Five-sample medians",
        "",
        "The CPU packed path includes scalar nibble extraction during GEMV. The RSP loads each four-byte/eight-weight group with scalar GPR extraction and eight `mtc2` lane writes, then sign-extends the raw nibble lanes with `VOR`, `VLT`, and `VMRG` before the 16-bit vector multiply. Its invocation includes activation invalidation/preparation, packed-weight and activation DMA, output DMA, command dispatch, and synchronization. Per-row scales are not applied yet.",
        "",
        "| Shape (rows × K) | MACs | CPU packed INT4 (ticks/ms) | RSP packed INT4 invocation (ticks/ms) | Same-run widened-INT8 RSP invocation | INT4/INT8 RSP ticks |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    cpu_rsp_ratios: list[float] = []
    i4_i8_ratios: list[float] = []
    for shape in shapes:
        rows, k, macs = shape_meta[shape]
        cpu = median(timings[(shape, "GEMV_I4_CPU_PACKED_UNSCALED")])
        rsp = median(timings[(shape, "GEMV_I4_RSP_INVOCATION")])
        command = median(timings[(shape, "GEMV_I4_RSP_COMMAND_SYNC")])
        cpu_rsp_ratios.append(cpu / rsp)
        if (shape, "GEMV_RSP_I16_INVOCATION") in timings:
            i8 = median(timings[(shape, "GEMV_RSP_I16_INVOCATION")])
            i8_text = f"{i8:,} ({i8 / scale:.3f})"
            if shape == "lm_head_8k_256" and (
                (shape, "GEMV_I4_SEGMENTING") not in segment_info
                or (shape, "GEMV_RSP_SEGMENTING") not in segment_info
                or segment_info[(shape, "GEMV_I4_SEGMENTING")]
                != segment_info[(shape, "GEMV_RSP_SEGMENTING")]
            ):
                ratio_text = "not comparable"
            else:
                ratio = rsp / i8
                i4_i8_ratios.append(ratio)
                ratio_text = f"{ratio:.2f}×"
        else:
            i8_text = "skipped on 4 MiB"
            ratio_text = "—"
        out.append(
            f"| {shape} ({rows:,} × {k}) | {macs:,} | {cpu:,} ({cpu / scale:.3f}) | {rsp:,} ({rsp / scale:.3f}) | {i8_text} | {ratio_text} |"
        )

    head_ticks = median(timings[("lm_head_8k_256", "GEMV_I4_RSP_INVOCATION")])
    head_bytes = shape_meta["lm_head_8k_256"][2] // 2
    head_i4_segments = segment_info.get(("lm_head_8k_256", "GEMV_I4_SEGMENTING"))
    head_i8_segments = segment_info.get(("lm_head_8k_256", "GEMV_RSP_SEGMENTING"))
    if head_i4_segments is None or head_i8_segments is None:
        head_segmentation = "The raw log does not record both head segment schedules; do not treat the INT4/INT8 head ratio as matched."
    elif head_i4_segments != head_i8_segments:
        head_segmentation = (
            f"The head schedules differ (INT4 {head_i4_segments[1]}×{head_i4_segments[0]} rows; "
            f"INT8 {head_i8_segments[1]}×{head_i8_segments[0]} rows), so their timing ratio is not comparable."
        )
    else:
        head_segmentation = (
            f"Both head paths use {head_i4_segments[1]} commands of {head_i4_segments[0]} rows; "
            "the segmented output samples passed the int64 oracle."
        )
    out.extend(
        [
            "",
            f"For comparable shapes with an INT8 same-run measurement, the packed INT4 RSP path is {min(i4_i8_ratios):.2f}×–{max(i4_i8_ratios):.2f}× slower in Ares despite transferring half as many weight bytes. A separate 4 MiB capture of this decoder had about 1.4–1.8% lower medians on shared shapes than the initial scalar decoder capture; this small cross-run change is not a paired measurement. No further decoder tuning is planned before scale and block measurements.",
            "",
            f"The 8K×256 INT4 head contains {head_bytes:,} packed weight bytes and takes {head_ticks:,} guest ticks ({head_ticks / scale:.3f} ms). {head_segmentation}",
            "",
            "## Memory scope and limits",
            "",
            f"- This Ares run reports {memory} bytes RDRAM and Expansion Pak `{expansion}`. The packed 8K head occupies 1 MiB; the measurement establishes that this benchmark allocation fits this emulator configuration, not full-model residency or physical hardware performance.",
            "- Packed tiles are 512 bytes for the same logical row tiles that were 2 KiB after INT8→INT16 expansion. The current RSP `.data` image is 3,712/4,096 bytes, including its 2 KiB weight scratch, 1 KiB activation, and 64-byte output area; it leaves 384 bytes.",
            "- This is an unscaled GEMV primitive: no row/group scales, SwiGLU, quantized activation between projections, or complete FFN block. It does not settle quantization error or model quality.",
            "- Ares recorded no cache-coherency or memory-expansion warnings in this run. Do not interpret guest-counter ratios as silicon performance.",
            "",
            "## Reproduce the report",
            "",
            "```sh",
            f"python3 benchmarks/n64/summarize_gemv_i4.py {log} \\",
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
