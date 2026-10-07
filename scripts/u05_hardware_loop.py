#!/usr/bin/env python3
"""Tight host loop for Tensor64 U05 RSP diagnostics.

Subcommands:
  prepare   Build the current clean HEAD in diagnostic-only mode.
  classify  Diagnose a retained capture without touching hardware.
  run       Upload/reboot, remain host-quiet, capture SRAM, classify.

Diagnostic runs are never calibration-eligible.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = ROOT / "dist/cost-primitives-rev4/rsp_compute_diag"
ROM_NAME = "Cost-Primitives-Schema17-Rev4-rsp_compute-PI5-7-15-1.z64"
ELF_NAME = "Cost-Primitives-Schema17-Rev4-rsp_compute-PI5-7-15-1.elf"
ROM = ARTIFACT_DIR / ROM_NAME
ELF = ARTIFACT_DIR / ELF_NAME
MANIFEST = ARTIFACT_DIR / "manifest.json"
CAPTURE_ROOT = ROOT / "benchmarks/n64/results/physical-sc64"
EXTRACTOR = ROOT / "benchmarks/n64/extract_hardware_telemetry.py"


class LoopError(RuntimeError):
    pass


def run(
    cmd: list[str],
    *,
    capture_output: bool = True,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    cp = subprocess.run(
        cmd,
        cwd=ROOT,
        text=True,
        capture_output=capture_output,
        env=env,
        check=False,
    )
    if not capture_output:
        return cp
    return cp


def guard() -> None:
    cp = run([str(ROOT / "scripts/check_upstream_main_only.sh")])
    if cp.returncode:
        raise LoopError(cp.stdout + cp.stderr)


def tracked_clean() -> bool:
    cp = run(["git", "status", "--short", "--untracked-files=no"])
    if cp.returncode:
        raise LoopError(cp.stderr)
    return not cp.stdout.strip()


def head() -> str:
    cp = run(["git", "rev-parse", "HEAD"])
    if cp.returncode:
        raise LoopError(cp.stderr)
    return cp.stdout.strip()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_extractor():
    spec = importlib.util.spec_from_file_location("t64_hw_extract", EXTRACTOR)
    if spec is None or spec.loader is None:
        raise LoopError("unable to load telemetry extractor")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify_manifest(*, require_current_head: bool = True) -> dict[str, Any]:
    guard()
    if not MANIFEST.is_file() or not ROM.is_file() or not ELF.is_file():
        raise LoopError("diagnostic artifact is missing; run 'prepare'")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    required = {
        "artifact_kind": "tensor64_cost_primitives_rev4_physical_build",
        "schema": 17,
        "cost_primitive_revision": 4,
        "cost_primitive_scope": "rsp_compute",
        "u05_rsp_diagnostics": True,
        "calibration_eligible": False,
        "tracked_source_dirty": False,
        "autorun_delay_ms": 250,
    }
    for key, expected in required.items():
        if manifest.get(key) != expected:
            raise LoopError(
                f"diagnostic manifest {key}={manifest.get(key)!r}; expected {expected!r}"
            )
    if sha256(ROM) != manifest["rom"]["sha256"]:
        raise LoopError("diagnostic ROM hash differs from manifest")
    if sha256(ELF) != manifest["elf"]["sha256"]:
        raise LoopError("diagnostic ELF hash differs from manifest")
    if require_current_head and manifest.get("source_commit") != head():
        raise LoopError(
            "diagnostic artifact source_commit is not current HEAD; run 'prepare'"
        )
    return manifest


def prepare() -> dict[str, Any]:
    guard()
    if not tracked_clean():
        raise LoopError("prepare requires a tracked-clean repository")
    env = os.environ.copy()
    env["T64_U05_RSP_DIAGNOSTICS"] = "1"
    env["T64_COST_REV4_BUILD_DIR"] = str(Path.home() / "n64build_u05_rsp_diag")
    cp = run(
        [
            str(ROOT / "scripts/build_cost_primitives_rev4_physical.sh"),
            "rsp_compute",
            str(ARTIFACT_DIR),
        ],
        env=env,
    )
    sys.stdout.write(cp.stdout)
    sys.stderr.write(cp.stderr)
    if cp.returncode:
        raise LoopError(f"diagnostic build failed with exit {cp.returncode}")
    manifest = verify_manifest()
    result = {
        "state": "prepared",
        "source_commit": manifest["source_commit"],
        "rom_build_id": manifest["rom_build_id"],
        "rom_sha256": manifest["rom"]["sha256"],
        "elf_sha256": manifest["elf"]["sha256"],
        "calibration_eligible": False,
        "next_action": "power-on-or-run-if-console-already-on",
    }
    return result


def classify_capture(capture_dir: Path) -> dict[str, Any]:
    capture_dir = capture_dir.resolve()
    metadata_path = capture_dir / "metadata.json"
    raw_path = capture_dir / "telemetry.sav"
    text_path = capture_dir / "telemetry.txt"
    if not metadata_path.is_file() or not raw_path.is_file():
        raise LoopError(f"capture is incomplete: {capture_dir}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    telemetry = (
        text_path.read_text(encoding="utf-8", errors="replace")
        if text_path.is_file()
        else ""
    )
    rows = [
        line
        for line in telemetry.splitlines()
        if line.startswith("T64BENCH,COST_PRIMITIVE,")
    ]

    extractor = load_extractor()
    image = raw_path.read_bytes()
    if len(image) != extractor.IMAGE_SIZE:
        raise LoopError(
            f"raw SRAM has {len(image)} bytes; expected {extractor.IMAGE_SIZE}"
        )
    live = extractor.parse_live_checkpoint(image)
    live_phase = extractor.describe_live_checkpoint(live) if live else None

    association = metadata.get("rom_telemetry_association", {})
    extraction = metadata.get("telemetry_extraction", {})
    expected_build_id = None
    if MANIFEST.is_file():
        try:
            expected_build_id = json.loads(
                MANIFEST.read_text(encoding="utf-8")
            ).get("rom_build_id")
        except (json.JSONDecodeError, OSError):
            pass

    complete = (
        extraction.get("complete") is True
        and len(rows) == 15
        and "STATUS,cost_primitives,passed" in telemetry
        and "T64BENCH,DONE" in telemetry
    )
    terminal_failed = (
        "STATUS,cost_primitives,failed" in telemetry
        and "T64BENCH,DONE" in telemetry
    )

    if complete:
        state = "complete-diagnostic"
        action = "remote-rerunnable"
        reason = "all 15 diagnostic rows completed; rebuild diagnostics off before calibration"
    elif terminal_failed:
        state = "terminal-failed"
        action = "remote-rerunnable"
        reason = "ROM reached a terminal failure without wedging"
    else:
        state = "incomplete"
        if live is not None and live["stage"] == 31:
            action = "manual-reset-needed"
            reason = f"U05 RSP path stopped at {live_phase}"
        elif live is not None:
            action = "manual-reset-needed"
            reason = f"benchmark stopped at {live_phase}"
        else:
            action = "manual-reset-needed"
            reason = "benchmark is incomplete and has no valid live checkpoint"

    build_id_matches = (
        expected_build_id is None
        or association.get("rom_build_id") == expected_build_id
    )
    if association.get("verified") is not True:
        state = "capture-association-failed"
        action = "manual-reset-needed"
        reason = "capture cannot be proven to belong to the staged diagnostic ROM"
    elif not build_id_matches:
        state = "stale-rom-capture"
        action = "manual-reset-needed"
        reason = "capture build ID does not match the staged diagnostic ROM"

    return {
        "state": state,
        "next_action": action,
        "reason": reason,
        "capture_dir": str(capture_dir),
        "rom_build_id": association.get("rom_build_id"),
        "rom_association_verified": association.get("verified") is True,
        "telemetry_validation": extraction.get("validation"),
        "cost_row_count": len(rows),
        "live_checkpoint": live,
        "live_phase": live_phase,
        "calibration_eligible": False,
    }


def latest_capture() -> Path:
    matches = sorted(
        CAPTURE_ROOT.glob("*-u05-loop-*"),
        key=lambda path: path.stat().st_mtime,
    )
    if not matches:
        raise LoopError("no U05 loop captures found")
    return matches[-1]


def physical_run(*, quiet_seconds: float) -> dict[str, Any]:
    guard()
    if not tracked_clean():
        raise LoopError("physical loop requires a tracked-clean repository")
    manifest = verify_manifest()
    if quiet_seconds < 1.0:
        raise LoopError("quiet window must be at least 1 second")

    stamp = dt.datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    label = f"u05-loop-{manifest['source_commit'][:7]}-{stamp}"

    upload = run(
        [
            sys.executable,
            str(ROOT / "scripts/sc64_live.py"),
            "upload",
            "--reboot",
            "--timeout",
            "20",
            "--label",
            label,
            str(ROM),
        ]
    )
    sys.stdout.write(upload.stdout)
    sys.stderr.write(upload.stderr)
    if upload.returncode:
        return {
            "state": "upload-failed",
            "next_action": "manual-reset-needed",
            "reason": f"SC64 upload/reboot exited {upload.returncode}",
            "calibration_eligible": False,
        }

    print(
        f"U05 host-quiet window: {quiet_seconds:.1f}s; "
        "no AUX/SRAM/debug access during this interval.",
        flush=True,
    )
    time.sleep(quiet_seconds)

    capture = run(
        [
            sys.executable,
            str(ROOT / "scripts/sc64_capture.py"),
            "--label",
            label,
            "--rom",
            str(ROM),
            "--elf",
            str(ELF),
            "--build-flags",
            (
                "MODEL_HARDWARE_TELEMETRY=1 MODEL_COST_PRIMITIVES=1 "
                "U05_RSP_DIAGNOSTICS=1 COST_PRIMITIVE_SCOPE=rsp_compute "
                "CALIBRATION_AUTORUN_DELAY_MS=250 "
                "BENCH_PI_LAT=5 BENCH_PI_PWD=7 BENCH_PI_PGS=15 BENCH_PI_RLS=1"
            ),
            "--expansion-pak",
            "present",
            "--notes",
            (
                "U05 tight-loop diagnostic only; not calibration eligible. "
                f"Host remained quiet for {quiet_seconds:.1f}s after upload/reboot."
            ),
        ]
    )
    sys.stdout.write(capture.stdout)
    sys.stderr.write(capture.stderr)
    if capture.returncode:
        return {
            "state": "capture-failed",
            "next_action": "manual-reset-needed",
            "reason": f"physical capture exited {capture.returncode}",
            "calibration_eligible": False,
        }

    capture_dir = None
    for line in reversed([line.strip() for line in capture.stdout.splitlines()]):
        path = Path(line)
        if path.is_dir():
            capture_dir = path
            break
    if capture_dir is None:
        capture_dir = latest_capture()
    return classify_capture(capture_dir)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("prepare")

    classify = sub.add_parser("classify")
    classify.add_argument("capture_dir", nargs="?", type=Path)

    run_parser = sub.add_parser("run")
    run_parser.add_argument(
        "--ack-n64-powered-on",
        action="store_true",
        help="required before any physical upload/capture",
    )
    run_parser.add_argument("--quiet-seconds", type=float, default=3.0)

    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare()
    elif args.command == "classify":
        result = classify_capture(args.capture_dir or latest_capture())
    else:
        if not args.ack_n64_powered_on:
            raise LoopError("refusing hardware run without --ack-n64-powered-on")
        result = physical_run(quiet_seconds=args.quiet_seconds)

    print(json.dumps(result, indent=2, sort_keys=True))
    if result.get("next_action") == "manual-reset-needed":
        return 3
    if result.get("state") in {"upload-failed", "capture-failed"}:
        return 2
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except LoopError as exc:
        sys.stderr.write(f"U05 LOOP ERROR: {exc}\n")
        raise SystemExit(2)
