#!/usr/bin/env python3
"""Tight diagnostic development loop for Tensor64 U05 RSP ROMs.

This is an orchestrator, not a second SC64 transport. Every hardware operation
is delegated to sc64_live.py or sc64_capture.py so their process lock remains
the single source of ownership.

Diagnostic ROMs are explicitly non-calibration-eligible, so this loop may poll
SRAM while they run. Calibration ROMs must continue to use the quiet-window
capture path instead.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
GUARD = ROOT / "scripts/check_upstream_main_only.sh"
LIVE = ROOT / "scripts/sc64_live.py"
CAPTURE = ROOT / "scripts/sc64_capture.py"
EXTRACTOR = ROOT / "benchmarks/n64/extract_hardware_telemetry.py"
PHYSICAL_ROOT = ROOT / "benchmarks/n64/results/physical-sc64"

HW_MAGIC = b"T64HW02\0"
HW_HEADER_BYTES = 32
HW_RUN = 0x52554E21
HW_DONE = 0x444F4E45
HW_PART = 0x50415254
VALID_MARKERS = {HW_RUN, HW_DONE, HW_PART}

MANUAL_RESET_EXIT = 4


class LoopError(RuntimeError):
    pass


def run(
    argv: list[str],
    *,
    timeout: float | None = None,
    check: bool = False,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        argv,
        cwd=ROOT,
        text=True,
        capture_output=True,
        timeout=timeout,
        check=check,
    )


def guard() -> None:
    cp = run(["zsh", str(GUARD)], timeout=10)
    if cp.returncode:
        raise LoopError(cp.stdout + cp.stderr)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_extractor():
    spec = importlib.util.spec_from_file_location("t64_hw_extract", EXTRACTOR)
    if spec is None or spec.loader is None:
        raise LoopError("could not load hardware telemetry extractor")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


EXTRACT = load_extractor()


def resolve_artifact(artifact_dir: Path) -> dict[str, Any]:
    guard()
    artifact_dir = artifact_dir.expanduser().resolve()
    manifest_path = artifact_dir / "manifest.json"
    if not manifest_path.is_file():
        raise LoopError(f"missing manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("cost_primitive_scope") != "rsp_compute":
        raise LoopError("u05-loop requires an rsp_compute artifact")
    if manifest.get("u05_rsp_diagnostics") is not True:
        raise LoopError("u05-loop requires u05_rsp_diagnostics=true")
    if manifest.get("calibration_eligible") is not False:
        raise LoopError("diagnostic artifact must be calibration_eligible=false")

    rom = artifact_dir / manifest["rom"]["file"]
    elf = artifact_dir / manifest["elf"]["file"]
    for path, expected in (
        (rom, manifest["rom"]["sha256"]),
        (elf, manifest["elf"]["sha256"]),
    ):
        if not path.is_file():
            raise LoopError(f"missing artifact: {path}")
        actual = sha256(path)
        if actual != expected:
            raise LoopError(
                f"artifact hash mismatch for {path.name}: {actual} != {expected}"
            )

    build_id = manifest.get("rom_build_id")
    if not isinstance(build_id, str) or not build_id.startswith("t64rom1:"):
        raise LoopError("manifest lacks a valid rom_build_id")
    if build_id.encode("ascii") not in rom.read_bytes():
        raise LoopError("embedded ROM build ID differs from manifest")

    head = run(["git", "rev-parse", "HEAD"], timeout=10, check=True).stdout.strip()
    dirty = run(
        ["git", "status", "--porcelain", "--untracked-files=no"],
        timeout=10,
        check=True,
    ).stdout.strip()
    if dirty:
        raise LoopError(
            "refusing physical diagnostic loop from tracked-dirty source"
        )
    if manifest.get("source_commit") != head:
        raise LoopError(
            "diagnostic artifact is not built from current HEAD: "
            f"{manifest.get('source_commit')} != {head}"
        )
    return {
        "dir": artifact_dir,
        "manifest_path": manifest_path,
        "manifest": manifest,
        "rom": rom,
        "elf": elf,
        "build_id": build_id,
    }


def inspect_sram(path: Path, expected_build_id: str) -> dict[str, Any]:
    image = path.read_bytes()
    result: dict[str, Any] = {
        "valid_header": False,
        "marker": None,
        "build_id_match": False,
        "live": None,
        "phase": None,
    }
    if len(image) != 32768 or image[:8] != HW_MAGIC:
        return result

    payload_len = struct.unpack_from(">I", image, 8)[0]
    marker = struct.unpack_from(">I", image, 16)[0]
    if marker not in VALID_MARKERS:
        return result
    payload_end = min(HW_HEADER_BYTES + payload_len, len(image))
    payload = image[HW_HEADER_BYTES:payload_end]
    result["valid_header"] = True
    result["marker"] = marker
    result["marker_name"] = {
        HW_RUN: "RUN",
        HW_DONE: "DONE",
        HW_PART: "PART",
    }[marker]
    result["build_id_match"] = expected_build_id.encode("ascii") in payload

    try:
        live = EXTRACT.parse_live_checkpoint(image)
    except ValueError as exc:
        result["live_error"] = str(exc)
        live = None
    if live is not None:
        result["live"] = live
        result["phase"] = EXTRACT.describe_live_checkpoint(live)
        result["progress_key"] = [
            live["sequence"],
            live["stage"],
            live["current"],
            live["total"],
            live["detail"],
            live["log_sequence"],
        ]
    return result


def live_capture(output: Path, *, elf: Path | None = None) -> None:
    argv = [
        sys.executable,
        str(LIVE),
        "capture",
        "--label",
        "u05-loop-poll",
        "--output",
        str(output),
    ]
    if elf is not None:
        argv += ["--elf", str(elf)]
    cp = run(argv, timeout=20)
    if cp.returncode:
        raise LoopError(
            f"SC64 diagnostic snapshot failed ({cp.returncode}):\n"
            + cp.stdout
            + cp.stderr
        )


def archive_final(
    *,
    artifact: dict[str, Any],
    label: str,
    notes: str,
) -> Path:
    cp = run(
        [
            sys.executable,
            str(CAPTURE),
            "--label",
            label,
            "--rom",
            str(artifact["rom"]),
            "--elf",
            str(artifact["elf"]),
            "--build-flags",
            (
                "MODEL_HARDWARE_TELEMETRY=1 MODEL_COST_PRIMITIVES=1 "
                "COST_PRIMITIVE_REVISION=4 COST_PRIMITIVE_SCOPE=rsp_compute "
                "U05_RSP_DIAGNOSTICS=1 "
                "BENCH_PI_LAT=5 BENCH_PI_PWD=7 BENCH_PI_PGS=15 BENCH_PI_RLS=1"
            ),
            "--expansion-pak",
            "present",
            "--notes",
            notes,
        ],
        timeout=30,
    )
    if cp.returncode:
        raise LoopError(
            f"final diagnostic evidence capture failed ({cp.returncode}):\n"
            + cp.stdout
            + cp.stderr
        )
    for line in reversed(cp.stdout.splitlines()):
        candidate = Path(line.strip())
        if candidate.is_dir():
            return candidate.resolve()
    matches = sorted(
        PHYSICAL_ROOT.glob(f"*-{label}"),
        key=lambda item: item.stat().st_mtime,
    )
    if matches:
        return matches[-1].resolve()
    raise LoopError("could not locate final diagnostic evidence bundle")


def upload(artifact: dict[str, Any], label: str) -> None:
    cp = run(
        [
            sys.executable,
            str(LIVE),
            "upload",
            "--reboot",
            "--label",
            label,
            "--timeout",
            "20",
            str(artifact["rom"]),
        ],
        timeout=30,
    )
    sys.stdout.write(cp.stdout)
    sys.stderr.write(cp.stderr)
    if cp.returncode:
        raise LoopError(f"diagnostic ROM upload failed with exit {cp.returncode}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--label", default="u05-rsp-diagnostic-loop")
    parser.add_argument(
        "--ack-power-cycle",
        action="store_true",
        help="record that this cycle began after a real N64 power-cycle",
    )
    parser.add_argument("--poll-interval", type=float, default=0.75)
    parser.add_argument(
        "--stall-seconds",
        type=float,
        default=2.5,
        help="unchanged durable checkpoint duration before declaring a wedge",
    )
    parser.add_argument("--timeout", type=float, default=12.0)
    parser.add_argument(
        "--preflight-only",
        action="store_true",
        help="verify artifact/HEAD contract without touching hardware",
    )
    args = parser.parse_args()

    if args.poll_interval < 0.25:
        raise LoopError("--poll-interval must be at least 0.25 seconds")
    if args.stall_seconds < args.poll_interval * 2:
        raise LoopError("--stall-seconds must span at least two poll intervals")
    if args.timeout <= args.stall_seconds:
        raise LoopError("--timeout must be greater than --stall-seconds")

    artifact = resolve_artifact(args.artifact_dir)
    summary = {
        "status": "u05_loop_ready",
        "source_commit": artifact["manifest"]["source_commit"],
        "rom_build_id": artifact["build_id"],
        "rom_sha256": artifact["manifest"]["rom"]["sha256"],
        "elf_sha256": artifact["manifest"]["elf"]["sha256"],
        "autorun_delay_ms": artifact["manifest"]["autorun_delay_ms"],
        "diagnostic_only": True,
        "calibration_eligible": False,
    }
    print(json.dumps(summary, sort_keys=True), flush=True)
    if args.preflight_only:
        return 0

    upload(artifact, args.label)

    started = time.monotonic()
    last_progress_key = None
    last_progress_at = started
    last_state: dict[str, Any] | None = None
    transition_count = 0

    with tempfile.TemporaryDirectory(prefix="t64-u05-loop-") as temporary:
        temp_root = Path(temporary)
        poll_index = 0
        while True:
            elapsed = time.monotonic() - started
            if elapsed >= args.timeout:
                outcome = "timeout"
                break
            time.sleep(args.poll_interval)
            poll_index += 1
            poll_dir = temp_root / f"poll-{poll_index:04d}"
            live_capture(poll_dir)
            state = inspect_sram(
                poll_dir / "telemetry.sav",
                artifact["build_id"],
            )
            last_state = state

            if not state["valid_header"] or not state["build_id_match"]:
                print(
                    "T64HOST,U05_POLL,"
                    f"index={poll_index},elapsed_s={elapsed:.3f},"
                    "state=awaiting_new_build",
                    flush=True,
                )
                continue

            progress_key = state.get("progress_key")
            if progress_key != last_progress_key:
                transition_count += 1
                last_progress_key = progress_key
                last_progress_at = time.monotonic()
                print(
                    "T64HOST,U05_PROGRESS,"
                    f"index={poll_index},marker={state['marker_name']},"
                    f"phase={state.get('phase')!r},"
                    f"transitions={transition_count}",
                    flush=True,
                )

            if state["marker"] == HW_DONE:
                outcome = "complete"
                break

            stable_for = time.monotonic() - last_progress_at
            if progress_key is not None and stable_for >= args.stall_seconds:
                outcome = "wedged"
                break

    notes = (
        "U05 diagnostic tight-loop capture; polling was allowed because the ROM "
        "manifest is calibration_eligible=false. "
        f"outcome={outcome}; ack_power_cycle={int(args.ack_power_cycle)}; "
        f"transitions={transition_count}; last_phase="
        f"{(last_state or {}).get('phase')!r}."
    )
    evidence = archive_final(
        artifact=artifact,
        label=args.label,
        notes=notes,
    )

    report = {
        **summary,
        "outcome": outcome,
        "transition_count": transition_count,
        "last_state": last_state,
        "evidence_dir": str(evidence),
        "manual_reset_required": outcome in {"wedged", "timeout"},
    }
    report_path = evidence / "u05-loop-report.json"
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, sort_keys=True), flush=True)

    if outcome == "complete":
        return 0
    print(
        "T64HOST,U05_MANUAL_RESET_REQUIRED=1,"
        f"reason={outcome},last_phase={(last_state or {}).get('phase')!r}",
        flush=True,
    )
    return MANUAL_RESET_EXIT


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (LoopError, subprocess.TimeoutExpired) as exc:
        sys.stderr.write(f"U05 LOOP ERROR: {exc}\n")
        raise SystemExit(2)
