#!/usr/bin/env python3
"""Strict verifier for ROM 1a telemetry extracted from the shared SRAM format."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from typing import Any

N64_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(N64_DIR))
from extract_hardware_telemetry import DONE, parse_payload  # noqa: E402

MANIFEST = Path(__file__).with_name("manifest.json")


def attributes(fields: list[str], line_number: int) -> dict[str, str]:
    result: dict[str, str] = {}
    for field in fields:
        key, sep, value = field.partition("=")
        if not sep or not key or key in result:
            raise ValueError(f"invalid or duplicate field at line {line_number}: {field!r}")
        result[key] = value
    return result


def u32(attrs: dict[str, str], key: str, line_number: int) -> int:
    try:
        value = int(attrs[key], 0)
    except (KeyError, ValueError) as exc:
        raise ValueError(f"invalid {key} at line {line_number}") from exc
    if not 0 <= value <= 0xFFFFFFFF:
        raise ValueError(f"{key} outside uint32 at line {line_number}")
    return value


def parse_attrs_from_record(line: str, line_number: int) -> dict[str, str]:
    fields = line.split(",")
    return attributes(fields[2:], line_number)


def verify_capture(payload: bytes | str, manifest: dict[str, Any] | None = None) -> dict[str, Any]:
    if manifest is None:
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    data = payload.encode("utf-8") if isinstance(payload, str) else payload
    text, schema = parse_payload(data, DONE)
    if schema != 1:
        raise ValueError(f"expected telemetry schema 1, found {schema}")

    lines = text.splitlines()
    metas = [line for line in lines if line.startswith("META,")]
    if sum("schema=1" in line and "kind=probe_rom1a" in line for line in metas) != 1:
        raise ValueError("expected exactly one ROM 1a schema META row")
    build_ids = [line.partition("=")[2] for line in metas if line.startswith("META,rom_build_id=")]
    # hardware_telemetry.c and main.c both emit the ID; repeats must agree.
    if len(set(build_ids)) != 1 or not build_ids[0]:
        raise ValueError("expected exactly one nonempty rom_build_id")

    expected_cases = [case["case_id"] for case in manifest["predictions"]]
    expected_case_fields = {}
    # Batch-k ids encode the shape after the k, e.g. batchk4_512x512.
    for case_id in expected_cases:
        shape = case_id.rsplit("_", 1)[1]
        rows, cols = (int(part) for part in shape.split("x"))
        k = 1
        if "batchk" in case_id:
            k = int(case_id.split("batchk", 1)[1].split("_", 1)[0])
        expected_case_fields[case_id] = (rows, cols, k)

    records: list[tuple[str, int, int, dict[str, str], int]] = []
    for line_number, line in enumerate(lines, 1):
        if not line.startswith("T64BENCH,ROM1A_SAMPLE,"):
            continue
        attrs = parse_attrs_from_record(line, line_number)
        case_id = attrs.get("case_id", "")
        if case_id not in expected_case_fields:
            raise ValueError(f"unexpected case_id at line {line_number}: {case_id!r}")
        try:
            sample = int(attrs["sample"], 0)
            order_index = int(attrs["order_index"], 0)
        except (KeyError, ValueError) as exc:
            raise ValueError(f"invalid sample/order at line {line_number}") from exc
        rows, cols, k = expected_case_fields[case_id]
        if (u32(attrs, "rows", line_number), u32(attrs, "cols", line_number),
                u32(attrs, "k", line_number)) != (rows, cols, k):
            raise ValueError(f"case geometry mismatch at line {line_number}")
        expected_macs = rows * cols * k
        if u32(attrs, "macs", line_number) != expected_macs:
            raise ValueError(f"MAC count mismatch at line {line_number}")
        if u32(attrs, "mismatches", line_number) != 0:
            raise ValueError(f"oracle mismatch at line {line_number}")
        if u32(attrs, "output_guard_ok", line_number) != 1:
            raise ValueError(f"output guard failed at line {line_number}")
        if u32(attrs, "dmem_canary_ok", line_number) != 1:
            raise ValueError(f"DMEM canary failed at line {line_number}")
        if attrs.get("output_crc", "").lower() != attrs.get("oracle_crc", "").lower():
            raise ValueError(f"output/oracle CRC mismatch at line {line_number}")

        dma_start = u32(attrs, "dma_raw_start", line_number)
        dma_issue = u32(attrs, "dma_raw_issue", line_number)
        dma_end = u32(attrs, "dma_raw_end", line_number)
        compute_start = u32(attrs, "compute_raw_start", line_number)
        compute_issue = u32(attrs, "compute_raw_issue", line_number)
        compute_end = u32(attrs, "compute_raw_end", line_number)
        if ((dma_end - dma_start) & 0xFFFFFFFF) != u32(attrs, "dma_ticks", line_number):
            raise ValueError(f"DMA raw-counter delta mismatch at line {line_number}")
        if ((compute_end - compute_start) & 0xFFFFFFFF) != u32(attrs, "compute_ticks", line_number):
            raise ValueError(f"compute raw-counter delta mismatch at line {line_number}")
        if ((dma_issue - dma_start) & 0xFFFFFFFF) >= ((dma_end - dma_start) & 0xFFFFFFFF):
            raise ValueError(f"DMA issue counter outside interval at line {line_number}")
        if ((compute_issue - compute_start) & 0xFFFFFFFF) >= ((compute_end - compute_start) & 0xFFFFFFFF):
            raise ValueError(f"compute issue counter outside interval at line {line_number}")
        if u32(attrs, "compute_only_macs", line_number) != 8 * 64 * k:
            raise ValueError(f"compute-only geometry mismatch at line {line_number}")
        records.append((case_id, sample, order_index, attrs, line_number))

    repetitions = int(manifest["repetitions"]["measured_samples_per_case"])
    if len(records) != len(expected_cases) * repetitions:
        raise ValueError(f"expected {len(expected_cases) * repetitions} sample rows; found {len(records)}")
    expected_order = []
    for sample in range(repetitions):
        order = expected_cases if sample % 2 == 0 else list(reversed(expected_cases))
        expected_order.extend((case_id, sample, pos) for pos, case_id in enumerate(order))
    observed_order = [(case_id, sample, pos) for case_id, sample, pos, _, _ in records]
    if observed_order != expected_order:
        raise ValueError("sample rows do not follow the frozen alternating case order")

    for case_id in expected_cases:
        seen = [sample for name, sample, _, _, _ in records if name == case_id]
        if seen != list(range(repetitions)):
            raise ValueError(f"case {case_id} has missing or duplicate repetitions")

    if sum(line == "T64BENCH,ROM1A_DONE,1" for line in lines) != 1:
        raise ValueError("missing or duplicate ROM1A_DONE terminal event")
    if sum(line == "STATUS,probe_rom1a,passed" for line in lines) != 1:
        raise ValueError("missing or duplicate passing ROM 1a status")
    if any(line.startswith("STATUS,probe_rom1a,") and line != "STATUS,probe_rom1a,passed" for line in lines):
        raise ValueError("capture contains a failing ROM 1a status")

    return {
        "status": "validated_complete",
        "schema": schema,
        "rom_build_id": build_ids[0],
        "cases": len(expected_cases),
        "sample_rows": len(records),
        "repetitions_per_case": repetitions,
        "physical_measurement": "pending_hil_capture",
    }


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("telemetry", type=Path)
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    report = verify_capture(args.telemetry.read_bytes(), manifest)
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
