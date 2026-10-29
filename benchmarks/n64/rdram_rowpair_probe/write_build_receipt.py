#!/usr/bin/env python3
"""Create a hash-bound host build receipt for the row-pair ROM."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

PROBE = Path(__file__).resolve().parent
REPO = PROBE.parents[2]
SOURCE_FILES = (
    "Makefile",
    "main.c",
    "gen_cases.py",
    "verify_capture.py",
    "write_build_receipt.py",
    "../crash_recovery.c",
    "../crash_recovery.h",
    "../sc64aux.c",
    "../sc64aux.h",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rom", type=Path, required=True)
    parser.add_argument("--case-list", type=Path, required=True)
    parser.add_argument("--build-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--build-dir", type=Path, required=True)
    args = parser.parse_args()
    rom = args.rom.expanduser().resolve()
    case_list_path = args.case_list.expanduser().resolve()
    output = args.output.expanduser().resolve()
    case_list = json.loads(case_list_path.read_text(encoding="utf-8"))
    if case_list.get("schema") != "t64_rdram_rowpair_cases_v1":
        raise SystemExit("unsupported generated case-list schema")
    rom_bytes = rom.read_bytes()
    if b"t64_rdram_rowpair_probe_v1" not in rom_bytes or args.build_id.encode() not in rom_bytes:
        raise SystemExit("ROM identity/build marker is absent from the linked image")
    commit = subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"],
        check=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    ).stdout.strip()
    receipt = {
        "schema": "t64_rdram_rowpair_build_receipt_v1",
        "evidence_class": "HOST-BUILD",
        "build_id": args.build_id,
        "source_commit": commit,
        "source_files_sha256": {name: sha256((PROBE / name).resolve()) for name in SOURCE_FILES},
        "rom_path": str(rom),
        "rom_bytes": len(rom_bytes),
        "rom_sha256": sha256(rom),
        "build_dir": str(args.build_dir.expanduser().resolve()),
        "case_list_path": str(case_list_path),
        "case_list_sha256": canonical_sha256(case_list),
        "physical_upload_performed": False,
        "physical_measurement_performed": False,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
