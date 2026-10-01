#!/usr/bin/env python3
"""Summarize and cross-check one Ares whole-pack residency capture."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def parse_log(path: Path) -> tuple[list[str], dict[str, list[list[str]]]]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    records: dict[str, list[list[str]]] = {}
    for line in lines:
        marker = line.find("T64BENCH,")
        if marker < 0:
            continue
        fields = line[marker:].split(",")
        if len(fields) >= 2:
            records.setdefault(fields[1], []).append(fields[2:])
    return lines, records


def fields_as_map(fields: list[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for field in fields:
        if "=" in field:
            key, value = field.split("=", 1)
            result[key] = value
    return result


def one_map(records: dict[str, list[list[str]]], name: str) -> dict[str, str]:
    rows = records.get(name, [])
    if len(rows) != 1:
        raise ValueError(f"expected one {name} record, found {len(rows)}")
    return fields_as_map(rows[0])


def make_report(
    log_path: Path,
    rom_path: Path,
    pack_path: Path,
    launch_settings: list[str],
    ares_version: str,
) -> str:
    lines, records = parse_log(log_path)
    if not records.get("DONE"):
        raise ValueError("capture has no final T64BENCH,DONE marker")
    if records.get("MODEL_RESIDENCY_ERROR") or records.get("ERROR"):
        raise ValueError("capture contains a Tensor64 error record")
    if not records.get("MODEL_RESIDENCY_DONE"):
        raise ValueError("capture did not complete model-pack validation and residency")

    start = one_map(records, "START")
    residency = one_map(records, "MODEL_RESIDENCY_START")
    format_row = one_map(records, "MODEL_RESIDENCY_FORMAT")
    provenance = one_map(records, "MODEL_RESIDENCY_PROVENANCE")
    state = one_map(records, "MODEL_RESIDENCY_STATE")
    mallinfo = one_map(records, "MODEL_RESIDENCY_HEAP")
    system_heap = one_map(records, "MODEL_RESIDENCY_SYSTEM_HEAP")
    validations = records.get("MODEL_RESIDENCY_VALIDATION", [])
    if len(validations) != 1:
        raise ValueError("capture is missing its model-pack validation summary")
    validation = ",".join(validations[0])

    pack_manifest_path = pack_path.with_suffix(pack_path.suffix + ".json")
    pack_manifest = json.loads(pack_manifest_path.read_text(encoding="utf-8"))
    rom_hash = digest(rom_path)
    pack_hash = digest(pack_path)
    if pack_hash != pack_manifest["pack_sha256"]:
        raise ValueError("pack digest differs from its export manifest")
    if pack_hash != digest(pack_path):
        raise ValueError("pack changed while creating the report")

    rdram_bytes = int(start["rdram_bytes"])
    expansion_pak = int(start["expansion_pak"])
    if rdram_bytes not in (4 * 1024 * 1024, 8 * 1024 * 1024):
        raise ValueError(f"unexpected RDRAM map: {rdram_bytes}")
    if expansion_pak != int(rdram_bytes == 8 * 1024 * 1024):
        raise ValueError("Expansion Pak setting does not match the reported memory map")
    if int(residency["pack_bytes"]) != pack_path.stat().st_size:
        raise ValueError("ROM's loaded pack size differs from the host artifact")
    if int(residency["tensor_count"]) != int(pack_manifest["tensor_count"]):
        raise ValueError("loaded tensor count differs from the pack manifest")
    if int(format_row["int8_bytes"]) != int(pack_manifest["int8_code_bytes"]):
        raise ValueError("INT8 code accounting differs from the pack manifest")
    if int(format_row["row_scale_bytes"]) != int(pack_manifest["fp32_row_scale_bytes"]):
        raise ValueError("scale accounting differs from the pack manifest")
    if int(format_row["fp32_bytes"]) != int(pack_manifest["fp32_unquantized_bytes"]):
        raise ValueError("FP32 norm accounting differs from the pack manifest")
    expected_live = sum(
        int(state[key])
        for key in (
            "kv_fp32_bytes",
            "conv_history_fp32_bytes",
            "planned_auxiliary_bytes",
        )
    ) + int(residency["pack_bytes"]) + int(format_row["descriptor_bytes"])
    if expected_live != int(state["requested_live_bytes"]):
        raise ValueError("requested simultaneous resident bytes do not add up")

    base_used = int(system_heap["baseline_used"])
    live_used = int(system_heap["live_used"])
    live_free = int(system_heap["live_free"])
    live_total = int(system_heap["live_total"])
    if live_total - live_used != live_free:
        raise ValueError("system heap total/used/free counters do not reconcile")
    heap_growth = live_used - base_used
    if heap_growth < expected_live:
        raise ValueError("system heap growth is smaller than requested live allocations")

    ticks_per_sec = int(start["ticks_per_sec"])
    load_seconds = int(residency["load_ticks"]) / ticks_per_sec
    validation_seconds = int(residency["validate_ticks"]) / ticks_per_sec
    memory_map = "8 MiB + Expansion Pak" if expansion_pak else "4 MiB base RDRAM"
    warning_lines = [line for line in lines if "warning" in line.lower()]

    out = [
        f"# Ares model residency capture — {memory_map}",
        "",
        f"- Ares: {ares_version}; native macOS/arm64 host",
        f"- RDRAM: {rdram_bytes:,} B; Expansion Pak: {bool(expansion_pak)}",
        f"- ROM: `{rom_path.name}`; {rom_path.stat().st_size:,} B; SHA-256 `{rom_hash}`",
        f"- Pack: `{pack_path.name}`; {pack_path.stat().st_size:,} B; SHA-256 `{pack_hash}`",
        f"- Ares CLI settings: `{', '.join(launch_settings)}`",
        f"- ROM capture log: `{log_path.name}`; SHA-256 `{digest(log_path)}`",
        "",
        "## Loaded one-format image",
        "",
        f"The ROM loaded and validated the {int(residency['tensor_count'])}-tensor v{int(residency['version'])} hybrid seed-42 pack. It contains {int(format_row['int8_bytes']):,} INT8 codes, {int(format_row['row_scale_bytes']):,} FP32 row scales, and {int(format_row['fp32_bytes']):,} FP32 norm bytes. The pack manifest identifies checkpoint `{provenance['checkpoint']}`, tokenizer `{provenance['tokenizer']}`, and dataset manifest `{provenance['manifest']}`.",
        "",
        "The loader reads the file directly into its final 16-byte-aligned RDRAM buffer. On-ROM validation checked tensor identities and shapes, bounded/non-overlapping ranges, alignment and zero padding, finite FP32 values, positive finite scales, and the symmetric INT8 code range. Each tensor view points into that buffer; no second payload copy is made.",
        "",
        "## Resident-memory measurement",
        "",
        f"- Simultaneously requested pack, tensor descriptors, FP32 KV state, FP32 convolution history, prompt IDs, activations, logits, and RSP buffers: **{int(state['requested_live_bytes']):,} B**.",
        f"- FP32 KV state: {int(state['kv_fp32_bytes']):,} B; convolution history: {int(state['conv_history_fp32_bytes']):,} B; auxiliary buffers: {int(state['planned_auxiliary_bytes']):,} B, including the {int(state['rsp_int16_tile_bytes']):,}-byte INT16 RSP weight tile.",
        f"- libdragon system heap: {live_used:,} B used of {live_total:,} B; {live_free:,} B free after the reservation. Heap use grew by {heap_growth:,} B from the pre-load baseline; the requested allocations account for {int(state['requested_live_bytes']):,} B of that growth.",
        f"- Ares guest-counter time to read the pack: {int(residency['load_ticks']):,} ticks ({load_seconds:.3f} s); to validate it: {int(residency['validate_ticks']):,} ticks ({validation_seconds:.3f} s). These are emulator guest counters, not physical N64 or SummerCart64 throughput measurements.",
        "",
        "The planned FP32 state/workspace is a memory reservation for the first decoder design, not an executed decoder or a process-wide peak. `sys_get_heap_stats` reports available heap; this report does not count the separately linked code/data/BSS image as heap. The benchmark ROM also retains its measurement-instrument allocations, so this is a conservative instrumented-ROM fit check.",
        "",
        "## Interpretation and next gate",
        "",
        f"The one-format pack plus planned runtime state and workspaces fit the {rdram_bytes // (1024 * 1024)} MiB Ares memory map with {live_free:,} B of heap remaining after all listed allocations. This closes only the resident-buffer allocation gate. It does not show that the N64 decoder computes correct logits or tokens, establish a real-console memory map, or measure usable token throughput.",
        "",
        "Next: connect this pack to a one-token hybrid decoder, compare logits and generated tokens against the host INT8 reference, and then repeat the resident measurement with the decoder's actual allocations. Calibrate physical N64 + Expansion Pak + SummerCart64 separately if that hardware is available. Keep the architecture and runtime choice open.",
        "",
        "## Reproduction",
        "",
        "Build from the repository root with:",
        "",
        "```sh",
        "make -C benchmarks/n64 \\",
        "  N64_INST=/Users/tech/.local/share/n64-toolchain clean",
        "",
        "make -C benchmarks/n64 \\",
        "  N64_INST=/Users/tech/.local/share/n64-toolchain \\",
        f"  MODEL_WEIGHTS_FILE=results/{pack_path.name}",
        "```",
        "",
        "Launch the preserved ROM from the repository root with:",
        "",
        "```sh",
        "/Applications/Ares.app/Contents/MacOS/ares \\",
        "  --setting Input/Defocus=Block \\",
        f"  --setting Nintendo64/ExpansionPak={'true' if expansion_pak else 'false'} \\",
        f"  benchmarks/n64/results/{rom_path.name} \\",
        f"  > benchmarks/n64/results/{log_path.name} 2>&1",
        "```",
        "",
        f"No line containing `warning` was found in the capture: {not warning_lines}.",
        "",
    ]
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--rom", type=Path, required=True)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--launch-setting", action="append", default=[])
    parser.add_argument("--ares-version", default="v148")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = make_report(
        args.log, args.rom, args.pack, args.launch_setting, args.ares_version
    )
    if args.output:
        args.output.write_text(report, encoding="utf-8")
    else:
        print(report)


if __name__ == "__main__":
    main()
