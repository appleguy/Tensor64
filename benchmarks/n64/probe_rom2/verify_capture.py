#!/usr/bin/env python3
"""Strictly validate an extracted ROM 2 T64HW payload against its frozen manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

N64_DIR = Path(__file__).resolve().parents[1]
if str(N64_DIR) not in sys.path:
    sys.path.insert(0, str(N64_DIR))
from extract_hardware_telemetry import DONE, parse_payload  # noqa: E402


TAGS = {"SP_DMA", "CACHE", "CPU"}


def verify_payload(payload: bytes, manifest: dict[str, object], mode: str = "physical") -> dict[str, int]:
    if mode not in {"physical", "functional"}:
        raise ValueError(f"unknown verification mode: {mode}")
    if not payload.endswith(b"\n"):
        raise ValueError("capture is missing a final newline")
    try:
        text, schema = parse_payload(payload, DONE)
    except ValueError as exc:
        raise ValueError(f"standard telemetry extractor rejected payload: {exc}") from exc
    if schema != 1:
        raise ValueError(f"expected telemetry schema 1, got {schema}")

    cases = manifest.get("cases")
    repetitions = manifest.get("repetitions")
    if not isinstance(cases, list) or not isinstance(repetitions, dict):
        raise ValueError("manifest has invalid cases or repetitions")
    expected_samples = int(repetitions["measured_per_case"])
    by_id = {int(case["id"]): case for case in cases}
    if len(by_id) != len(cases):
        raise ValueError("manifest has duplicate case ids")

    rows = text.splitlines()
    metas = [row for row in rows if row.startswith("META,")]
    if len(metas) != 1 or "kind=probe_rom2" not in metas[0] or "schema=1" not in metas[0]:
        raise ValueError("capture must contain exactly one ROM 2 schema-1 META row")
    if "ticks_per_second=46875000" not in metas[0]:
        raise ValueError("capture META lacks the nominal CP0 Count tick rate")
    if "pi_timing=5/5/15/1" not in metas[0]:
        raise ValueError("capture META does not identify the frozen PI timing profile")
    statuses = [row for row in rows if row == "STATUS,probe_rom2,passed"]
    terminals = [row for row in rows if row == "T64BENCH,PROBE_ROM2_DONE,1"]
    if len(statuses) != 1 or len(terminals) != 1:
        raise ValueError("capture lacks unique passing status and terminal event")

    seen: set[tuple[int, int]] = set()
    pi_cases = 0
    for line_no, row in enumerate(rows, start=1):
        tag = row.partition(",")[0]
        if tag not in TAGS:
            continue
        fields = row.split(",")
        if len(fields) != 12:
            raise ValueError(f"line {line_no}: expected 11 positional fields after tag")
        try:
            case_id, sample = int(fields[1]), int(fields[2])
            start, issue, work_start, work_end, pi_end = [int(x, 16) for x in fields[3:8]]
            result_crc, pi_crc = [int(x, 16) for x in fields[8:10]]
            valid, overlap = int(fields[10]), int(fields[11])
        except ValueError as exc:
            raise ValueError(f"line {line_no}: malformed numeric field") from exc
        if case_id not in by_id:
            raise ValueError(f"line {line_no}: unknown case id {case_id}")
        case = by_id[case_id]
        family = case["family"]
        expected_tag = {"SP_DMA": "SP_DMA", "CACHE": "CACHE", "CPU_GEMV": "CPU"}.get(family)
        if tag != expected_tag:
            raise ValueError(f"line {line_no}: tag {tag} does not match case family {family}")
        key = (case_id, sample)
        if key in seen or sample not in range(expected_samples):
            raise ValueError(f"line {line_no}: duplicate or invalid sample {key}")
        seen.add(key)
        expected_crc = int(str(case["expected_result_crc32"]), 16)
        if result_crc != expected_crc:
            raise ValueError(f"line {line_no}: result CRC mismatch for case {case_id}")
        if valid != 1:
            raise ValueError(f"line {line_no}: byte/oracle/guard validation failed")
        if family == "SP_DMA":
            concurrent = case["settings"]["condition"] == "pi_pwd5"
        elif family == "CACHE":
            concurrent = case["settings"]["condition"] == "pi_pwd5"
        else:
            concurrent = case["settings"]["condition"] == "pi_pwd5"
        if concurrent:
            pi_cases += 1
            expected_pi_crc = int(str(manifest["pi_stream"]["expected_dma_crc32"]), 16)
            if pi_crc != expected_pi_crc or pi_end == 0:
                raise ValueError(f"line {line_no}: PI payload CRC/completion missing")
            if mode == "physical" and overlap != 1:
                raise ValueError(f"line {line_no}: PI DMA was not active across the measured work")
            if mode == "functional" and overlap not in {0, 1}:
                raise ValueError(f"line {line_no}: invalid functional overlap marker")
        elif pi_crc != 0 or pi_end != 0 or overlap != 0:
            raise ValueError(f"line {line_no}: solo case unexpectedly reports PI activity")
        if not all(0 <= v <= 0xFFFFFFFF for v in (start, issue, work_start, work_end, pi_end)):
            raise ValueError(f"line {line_no}: CP0 Count outside uint32 range")
        # Modular differences preserve valid order across CP0 Count wrap.
        if ((issue - start) & 0xFFFFFFFF) > 0x7FFFFFFF or \
           ((work_start - issue) & 0xFFFFFFFF) > 0x7FFFFFFF or \
           ((work_end - work_start) & 0xFFFFFFFF) > 0x7FFFFFFF:
            raise ValueError(f"line {line_no}: timestamp ordering is invalid")

    expected = {(case_id, sample) for case_id in by_id for sample in range(expected_samples)}
    if seen != expected:
        missing = sorted(expected - seen)
        extra = sorted(seen - expected)
        raise ValueError(f"record coverage mismatch: missing={missing[:8]} extra={extra[:8]}")
    if len(seen) != int(manifest["record_count"]):
        raise ValueError("record count disagrees with manifest")
    return {"cases": len(by_id), "records": len(seen), "pi_overlap_records": pi_cases}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("payload", type=Path, help="extracted telemetry payload from extract_hardware_telemetry.py")
    parser.add_argument("--manifest", type=Path, default=Path(__file__).with_name("run_manifest.json"))
    parser.add_argument("--mode", choices=("physical", "functional"), default="physical")
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    summary = verify_payload(args.payload.read_bytes(), manifest, args.mode)
    print(json.dumps({"status": "passed", **summary}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
