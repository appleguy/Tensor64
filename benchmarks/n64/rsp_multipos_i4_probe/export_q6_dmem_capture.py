#!/usr/bin/env python3
"""Export raw DMEM snapshots from a trace capture without rewriting their bytes.

The exporter requires the ROM's input-manifest marker, a matching ROM file, and
the caller-declared complete run/group matrix. PHYS is intentionally not an
exportable label: the current strict physical verifier does not authenticate
this diagnostic ROM's DMEM stream.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

from replay_q6_dmem import (Q6_DIAGNOSTIC_ROM_SHA256, Q6_INPUT_MANIFEST_SHA256,
                            STATE_BYTES, ReplayError, _decode_capture,
                            _expected_matrix, sha256)


def export(capture: Path, input_manifest_path: Path, rom_path: Path,
           output_dir: Path, evidence_class: str, run_json_path: Path | None = None) -> dict:
    if evidence_class not in {"HOST", "EMU", "SIM", "PHYS"}:
        raise ReplayError("unsupported evidence class")
    capture_bytes = capture.read_bytes()
    input_bytes = input_manifest_path.read_bytes()
    rom_bytes = rom_path.read_bytes()
    try:
        inputs = json.loads(input_bytes)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise ReplayError(f"invalid input manifest JSON: {exc}") from exc
    if not isinstance(inputs, dict) or inputs.get("schema") != "tensor64.q6-dmem-inputs.v1":
        raise ReplayError("unsupported Q6 DMEM input manifest")
    expected_keys = _expected_matrix(inputs)
    input_hash = sha256(input_bytes)
    if input_hash != Q6_INPUT_MANIFEST_SHA256:
        raise ReplayError("supplied input manifest is not the pinned Q6 diagnostic manifest")
    rom_hash = sha256(rom_bytes)
    if rom_hash != Q6_DIAGNOSTIC_ROM_SHA256:
        raise ReplayError("supplied ROM is not the pinned Q6 diagnostic ROM")
    snapshots = _decode_capture(capture_bytes, expected_keys, input_hash)
    physical_report = None
    if evidence_class == "PHYS":
        if run_json_path is None:
            raise ReplayError("PHYS export requires the SC64 run.json receipt")
        from verify_q6_dmem_physical import verify
        physical_report = verify(run_json_path, capture, rom_path, input_manifest_path)
    if output_dir.exists():
        raise ReplayError(f"refusing to overwrite existing evidence directory: {output_dir}")

    output_dir.mkdir(parents=True)
    snapshot_dir = output_dir / "snapshots"
    snapshot_dir.mkdir()
    rows = []
    for key in expected_keys:
        m, schedule, trial, fixture, group = key
        name = f"f{fixture}_m{m}_{schedule}_t{trial}_g{group}.dmem"
        data = snapshots[key]
        (snapshot_dir / name).write_bytes(data)
        rows.append({"m": m, "schedule": schedule, "trial": trial, "fixture": fixture,
                     "group": group, "file": f"snapshots/{name}", "sha256": sha256(data)})
    kind = {"HOST": "host_capture", "EMU": "emulator", "SIM": "simulator",
            "PHYS": "sc64_usb_debug_capture"}[evidence_class]
    acquisition = {"kind": kind, "capture_sha256": sha256(capture_bytes),
                   "capture_size_bytes": len(capture_bytes)}
    if physical_report is not None:
        report_path = output_dir / "physical_verification.json"
        report_path.write_text(json.dumps(physical_report, indent=2, sort_keys=True) + "\n",
                                encoding="utf-8")
        acquisition.update({"verified_by": "verify_q6_dmem_physical.py",
                            "verification_report": report_path.name,
                            "verification_report_sha256": sha256(report_path.read_bytes()),
                            "run_json": str(run_json_path.resolve()),
                            "run_json_sha256": sha256(run_json_path.read_bytes())})
    manifest = {
        "schema": "tensor64.q6-dmem-capture.v1",
        "evidence_class": evidence_class,
        "acquisition": acquisition,
        "input_manifest_sha256": input_hash,
        "rom_sha256": rom_hash,
        "snapshot_bytes": STATE_BYTES,
        "snapshots": rows,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--input-manifest", type=Path, required=True)
    parser.add_argument("--rom", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--evidence-class", choices=("HOST", "EMU", "SIM", "PHYS"), required=True)
    parser.add_argument("--run-json", type=Path,
                        help="required only for PHYS acquisition receipts")
    args = parser.parse_args(argv)
    try:
        result = export(args.capture, args.input_manifest, args.rom, args.output,
                        args.evidence_class, args.run_json)
    except (OSError, UnicodeError, ReplayError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"manifest": str(args.output / "manifest.json"),
                      "snapshot_count": len(result["snapshots"]),
                      "input_manifest_sha256": result["input_manifest_sha256"],
                      "rom_sha256": result["rom_sha256"],
                      "evidence_class": result["evidence_class"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
