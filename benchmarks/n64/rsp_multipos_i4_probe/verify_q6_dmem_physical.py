#!/usr/bin/env python3
"""Verify the physical provenance and complete DMEM trace for the Q6 diagnostic."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import re
import sys

from replay_q6_dmem import (Q6_DIAGNOSTIC_ROM_SHA256, Q6_INPUT_MANIFEST_SHA256,
                            ReplayError, _decode_capture, _expected_matrix, sha256)
from runner_capture_binding import validate_runner_capture_binding


def verify(run_path: Path, capture_path: Path, rom_path: Path,
           input_manifest_path: Path) -> dict:
    raw_run = run_path.read_bytes()
    run = json.loads(raw_run)
    raw = capture_path.read_bytes()
    rom = rom_path.read_bytes()
    inputs_raw = input_manifest_path.read_bytes()
    if not isinstance(run, dict) or run.get("schema") != "tensor64.q6-dmem-physical-run.v1":
        raise ReplayError("unsupported physical run receipt")
    if run.get("purpose") != "Q6 diagnostic DMEM correctness acquisition; no timing claim":
        raise ReplayError("run receipt purpose mismatch")
    if sha256(rom) != Q6_DIAGNOSTIC_ROM_SHA256 or run.get("rom_sha256") != Q6_DIAGNOSTIC_ROM_SHA256:
        raise ReplayError("physical run does not bind the pinned diagnostic ROM")
    if Path(run.get("rom", "")).resolve() != rom_path.resolve() or run.get("rom_size") != len(rom):
        raise ReplayError("physical run ROM path/size mismatch")
    if sha256(inputs_raw) != Q6_INPUT_MANIFEST_SHA256 or run.get("input_manifest_sha256") != Q6_INPUT_MANIFEST_SHA256:
        raise ReplayError("physical run does not bind the pinned input manifest")
    if Path(run.get("input_manifest", "")).resolve() != input_manifest_path.resolve():
        raise ReplayError("physical run input manifest path mismatch")
    pin = run.get("repo_pin")
    if (not isinstance(pin, dict) or pin.get("schema") != "tensor64-sc64-pin-v1" or
            not re.fullmatch(r"[0-9a-f]{40}", str(pin.get("commit", ""))) or
            pin.get("all_modules_match") is not True):
        raise ReplayError("run receipt lacks a valid clean SC64 repository pin")
    if (run.get("status") != "complete" or run.get("teardown_reboot") is not True or
            run.get("teardown_park_upload_succeeded") is not True):
        raise ReplayError("physical acquisition did not complete with verified stock park upload")
    upload = run.get("upload")
    if not isinstance(upload, dict) or upload.get("returncode") != 0:
        raise ReplayError("successful ROM upload is not recorded")
    for key in ("started_utc", "finished_utc", "upload_completed_utc"):
        value = run.get(key)
        try:
            stamp = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
        except (AttributeError, ValueError) as exc:
            raise ReplayError(f"invalid physical run {key}") from exc
        if stamp.tzinfo is None or stamp.utcoffset() != dt.timedelta(0):
            raise ReplayError(f"physical run {key} must be UTC")
    if not run["started_utc"] <= run["upload_completed_utc"] <= run["finished_utc"]:
        raise ReplayError("physical run timestamps are out of order")
    if len(raw) != run.get("capture_size_bytes") or sha256(raw) != run.get("capture_sha256"):
        raise ReplayError("capture bytes differ from physical run receipt")
    validate_runner_capture_binding(raw, run)
    lines = raw.decode("ascii", errors="strict").splitlines()
    starts = [line for line in lines if line.startswith("T64MPQTRACE,START,")]
    dones = [line for line in lines if line.startswith("T64MPQTRACE,DONE,")]
    failures = [line for line in lines if line.startswith("T64MPQTRACE,FAIL,")]
    if len(starts) != 1 or dones != ["T64MPQTRACE,DONE,ok=1,physical_performance_claim=false"] or failures:
        raise ReplayError("physical capture lacks one successful terminal trace sequence")
    start = starts[0]
    required = ("scope=diagnostic_only", "fixture=0", "m_values=1:2",
                f"input_manifest_sha256={Q6_INPUT_MANIFEST_SHA256}", "timing_claim=false")
    if any(part not in start for part in required):
        raise ReplayError("physical guest START identity does not match the pinned diagnostic contract")
    expected = _expected_matrix(json.loads(inputs_raw))
    decoded = _decode_capture(raw, expected, Q6_INPUT_MANIFEST_SHA256)
    return {
        "schema": "tensor64.q6-dmem-physical-verification.v1",
        "evidence_class": "PHYS",
        "run_json_sha256": sha256(raw_run),
        "capture_sha256": sha256(raw), "capture_size_bytes": len(raw),
        "rom_sha256": Q6_DIAGNOSTIC_ROM_SHA256,
        "input_manifest_sha256": Q6_INPUT_MANIFEST_SHA256,
        "runner_session_id": run["runner_session_id"],
        "repo_commit": pin["commit"],
        "snapshot_count": len(decoded), "snapshot_bytes_each": 0xDA0,
        "guest_terminal": "T64MPQTRACE,DONE,ok=1,physical_performance_claim=false",
        "teardown_park_upload_succeeded": True,
        "limits": ["single physical correctness diagnostic", "no timing or throughput claim",
                   "no independent SC64 ROM readback is available in the installed deployer"]
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-json", type=Path, required=True)
    p.add_argument("--capture", type=Path, required=True)
    p.add_argument("--rom", type=Path, required=True)
    p.add_argument("--input-manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args(argv)
    try:
        report = verify(a.run_json, a.capture, a.rom, a.input_manifest)
        if a.output.exists():
            raise ReplayError(f"refusing to overwrite verification report: {a.output}")
        a.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    except (OSError, UnicodeError, json.JSONDecodeError, ReplayError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps({"evidence_class": "PHYS", "snapshot_count": report["snapshot_count"],
                      "report_sha256": sha256(a.output.read_bytes())}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
