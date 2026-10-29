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
import re
import sys

from replay_q6_dmem import STATE_BYTES, ReplayError, _expected_matrix, sha256


FIELDS = re.compile(r"^T64MPQTRACE,DMEM,fixture=(\d+),m=(\d+),schedule=([ASN]),"
                    r"repeat=(\d+),g=(\d+),offset=(\d+),hex=([0-9a-f]+)$")
START = re.compile(r"^T64MPQTRACE,START,.*input_manifest_sha256=([0-9a-f]{64})(?:,|$)")


def export(capture: Path, input_manifest_path: Path, rom_path: Path,
           output_dir: Path, evidence_class: str) -> dict:
    if evidence_class not in {"HOST", "EMU", "SIM"}:
        raise ReplayError("export supports HOST, EMU, or SIM only; PHYS needs a verified acquisition receipt")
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
    lines = capture_bytes.decode("ascii", errors="strict").splitlines()
    starts = [match.group(1) for line in lines if (match := START.fullmatch(line))]
    if len(starts) != 1 or starts[0] != input_hash:
        raise ReplayError("capture must contain one START marker matching the supplied input manifest SHA-256")

    buffers: dict[tuple[int, str, int, int, int], bytearray] = {}
    for line in lines:
        if not line.startswith("T64MPQTRACE,DMEM,"):
            continue
        match = FIELDS.fullmatch(line)
        if match is None:
            raise ReplayError(f"malformed raw DMEM record: {line[:100]}")
        fixture, m, schedule, trial, group, offset = match.groups()[:6]
        key = (int(m), schedule, int(trial), int(fixture), int(group))
        if key not in expected_keys:
            raise ReplayError(f"unexpected raw DMEM run/group key {key}")
        data = bytes.fromhex(match.group(7))
        if not data or len(data) > 64 or len(match.group(7)) != len(data) * 2:
            raise ReplayError(f"invalid DMEM chunk size for {key} at offset {offset}")
        offset_value = int(offset)
        if offset_value < 0 or offset_value + len(data) > STATE_BYTES or offset_value % 64:
            raise ReplayError(f"invalid DMEM chunk offset for {key}: {offset_value}")
        target = buffers.setdefault(key, bytearray(STATE_BYTES))
        present = buffers.setdefault((key, "coverage"), bytearray(STATE_BYTES))
        if any(present[offset_value:offset_value + len(data)]):
            raise ReplayError(f"duplicate/overlapping DMEM chunk for {key} at {offset_value}")
        target[offset_value:offset_value + len(data)] = data
        present[offset_value:offset_value + len(data)] = b"\1" * len(data)

    # Drop coverage entries, then require every expected snapshot and every byte.
    snapshots: dict[tuple[int, str, int, int, int], bytes] = {}
    for key in expected_keys:
        coverage_key = (key, "coverage")
        if key not in buffers or coverage_key not in buffers or any(b == 0 for b in buffers[coverage_key]):
            raise ReplayError(f"capture is missing a complete raw DMEM snapshot for {key}")
        snapshots[key] = bytes(buffers[key])
    if len([key for key in buffers if isinstance(key[0], int)]) != len(expected_keys):
        raise ReplayError("capture contains extra raw DMEM snapshots")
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
    kind = {"HOST": "host_capture", "EMU": "emulator", "SIM": "simulator"}[evidence_class]
    manifest = {
        "schema": "tensor64.q6-dmem-capture.v1",
        "evidence_class": evidence_class,
        "acquisition": {"kind": kind, "capture_sha256": sha256(capture_bytes),
                        "capture_size_bytes": len(capture_bytes)},
        "input_manifest_sha256": input_hash,
        "rom_sha256": sha256(rom_bytes),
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
    parser.add_argument("--evidence-class", choices=("HOST", "EMU", "SIM"), required=True)
    args = parser.parse_args(argv)
    try:
        result = export(args.capture, args.input_manifest, args.rom, args.output, args.evidence_class)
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
