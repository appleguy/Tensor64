#!/usr/bin/env python3
"""Tight host loop for Tensor64 U05 RSP diagnostics and calibration runs.

Subcommands:
  prepare   Build the current clean HEAD in diagnostic or calibration mode.
  classify  Diagnose a retained capture without touching hardware.
  run       Upload/reboot, remain host-quiet, capture SRAM, classify.

Diagnostic runs are never calibration-eligible.  Calibration runs require
--calibration on prepare/run/classify and a manifest built with diagnostics
off; only a capture that satisfies every U05 calibration acceptance check is
reported calibration-eligible.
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
ROM_NAME = "Cost-Primitives-Schema17-Rev4-rsp_compute-PI5-7-15-1.z64"
ELF_NAME = "Cost-Primitives-Schema17-Rev4-rsp_compute-PI5-7-15-1.elf"
DIAG_ARTIFACT_DIR = ROOT / "dist/cost-primitives-rev4/rsp_compute_diag"
CALIB_ARTIFACT_DIR = ROOT / "dist/cost-primitives-rev4/rsp_compute"
ARTIFACT_DIR = DIAG_ARTIFACT_DIR
ROM = ARTIFACT_DIR / ROM_NAME
ELF = ARTIFACT_DIR / ELF_NAME
MANIFEST = ARTIFACT_DIR / "manifest.json"
CAPTURE_ROOT = ROOT / "benchmarks/n64/results/physical-sc64"
EXTRACTOR = ROOT / "benchmarks/n64/extract_hardware_telemetry.py"

MODE_CONFIG: dict[str, dict[str, Any]] = {
    "diagnostic": {
        "artifact_dir": DIAG_ARTIFACT_DIR,
        "rsp_diagnostics_env": "1",
        "build_subdir": "n64build_u05_rsp_diag",
        "autorun_delay_ms": 250,
        "label_prefix": "u05-loop",
        "min_quiet_seconds": 1.0,
    },
    "calibration": {
        "artifact_dir": CALIB_ARTIFACT_DIR,
        "rsp_diagnostics_env": "0",
        "build_subdir": "n64build_u05_rsp_calib",
        "autorun_delay_ms": 1500,
        "label_prefix": "u05-calib",
        "min_quiet_seconds": 10.0,
    },
}


def mode_name(calibration: bool) -> str:
    return "calibration" if calibration else "diagnostic"


def select_mode(calibration: bool) -> str:
    global ARTIFACT_DIR, ROM, ELF, MANIFEST
    mode = mode_name(calibration)
    ARTIFACT_DIR = MODE_CONFIG[mode]["artifact_dir"]
    ROM = ARTIFACT_DIR / ROM_NAME
    ELF = ARTIFACT_DIR / ELF_NAME
    MANIFEST = ARTIFACT_DIR / "manifest.json"
    return mode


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


def verify_manifest(
    mode: str = "diagnostic", *, require_current_head: bool = True
) -> dict[str, Any]:
    guard()
    if not MANIFEST.is_file() or not ROM.is_file() or not ELF.is_file():
        raise LoopError(f"{mode} artifact is missing; run 'prepare --{mode}'")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    mode_flags: dict[str, Any]
    if mode == "calibration":
        mode_flags = {
            "u05_rsp_diagnostics": False,
            "calibration_eligible": True,
            "autorun_delay_ms": 1500,
        }
    else:
        mode_flags = {
            "u05_rsp_diagnostics": True,
            "calibration_eligible": False,
            "autorun_delay_ms": 250,
        }
    required = {
        "artifact_kind": "tensor64_cost_primitives_rev4_physical_build",
        "schema": 17,
        "cost_primitive_revision": 4,
        "cost_primitive_scope": "rsp_compute",
        "tracked_source_dirty": False,
        **mode_flags,
    }
    for key, expected in required.items():
        if manifest.get(key) != expected:
            raise LoopError(
                f"{mode} manifest {key}={manifest.get(key)!r}; expected {expected!r}"
            )
    if sha256(ROM) != manifest["rom"]["sha256"]:
        raise LoopError(f"{mode} ROM hash differs from manifest")
    if sha256(ELF) != manifest["elf"]["sha256"]:
        raise LoopError(f"{mode} ELF hash differs from manifest")
    if require_current_head and manifest.get("source_commit") != head():
        raise LoopError(
            f"{mode} artifact source_commit is not current HEAD; run 'prepare'"
        )
    return manifest


def prepare(mode: str = "diagnostic") -> dict[str, Any]:
    guard()
    if not tracked_clean():
        raise LoopError("prepare requires a tracked-clean repository")
    config = MODE_CONFIG[mode]
    env = os.environ.copy()
    env["T64_U05_RSP_DIAGNOSTICS"] = config["rsp_diagnostics_env"]
    env["T64_COST_REV4_BUILD_DIR"] = str(
        Path(os.environ.get("T64_WORK", "/Volumes/NVM/AI Coding Projects/Tensor64-work"))
        / "n64build" / config["build_subdir"]
    )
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
        raise LoopError(f"{mode} build failed with exit {cp.returncode}")
    manifest = verify_manifest(mode)
    calibration = mode == "calibration"
    result = {
        "state": "prepared",
        "mode": mode,
        "source_commit": manifest["source_commit"],
        "rom_build_id": manifest["rom_build_id"],
        "rom_sha256": manifest["rom"]["sha256"],
        "elf_sha256": manifest["elf"]["sha256"],
        "calibration_eligible": calibration,
        "next_action": "power-on-or-run-if-console-already-on",
    }
    return result


def staged_manifest_integrity(manifest: dict[str, Any]) -> tuple[bool, str | None]:
    """Check staged ROM/ELF still hash to the staged manifest (no guard)."""
    rom_field = manifest.get("rom") or {}
    elf_field = manifest.get("elf") or {}
    if not ROM.is_file() or not ELF.is_file():
        return False, "staged ROM/ELF missing"
    for name, path, record in (("ROM", ROM, rom_field), ("ELF", ELF, elf_field)):
        expected = record.get("sha256")
        if not isinstance(expected, str) or len(expected) != 64:
            return False, f"manifest missing valid {name} sha256"
        if sha256(path) != expected:
            return False, f"staged {name} hash differs from manifest"
    return True, None


def capture_tracked_dirty(git_status_text: str | None) -> bool | None:
    """True when the capture-time porcelain status shows tracked changes.

    Untracked entries are ignored: retained captures and dist artifacts are
    untracked by policy. Returns None when no capture-time status was
    preserved.
    """
    if git_status_text is None:
        return None
    header, separator, body = git_status_text.partition("--- stdout ---")
    if not separator or "exit=0" not in header.splitlines():
        return None
    stdout, separator, stderr = body.partition("--- stderr ---")
    if not separator or stderr.strip():
        return None
    for line in stdout.splitlines():
        if not line.strip() or line.startswith(("## ", "?? ")):
            continue
        return True
    return False


EXPECTED_U05_FEATURE_VALUES = ("2048", "4096", "8192", "16384", "49152")
EXPECTED_U05_SAMPLES = ("0", "1", "2")


def telemetry_fields(line: str, *, prefix_columns: int = 2) -> dict[str, str] | None:
    """Parse comma-separated key/value telemetry; reject duplicate/malformed keys."""
    fields: dict[str, str] = {}
    for token in line.split(",")[prefix_columns:]:
        key, separator, value = token.partition("=")
        if not separator or not key or key in fields:
            return None
        fields[key] = value
    return fields


def calibration_row_matrix(rows: list[str]) -> bool:
    expected = {
        (feature, sample)
        for feature in EXPECTED_U05_FEATURE_VALUES
        for sample in EXPECTED_U05_SAMPLES
    }
    observed: set[tuple[str, str]] = set()
    if len(rows) != len(expected):
        return False
    for row in rows:
        fields = telemetry_fields(row)
        if fields is None or fields.get("event_kind") != "RSP_GEMV_CHUNK":
            return False
        key = (fields.get("feature_value", ""), fields.get("sample", ""))
        if key not in expected or key in observed:
            return False
        observed.add(key)
    return observed == expected


def calibration_build_flags(flags: str) -> bool:
    required = {
        "MODEL_HARDWARE_TELEMETRY": "1",
        "MODEL_COST_PRIMITIVES": "1",
        "U05_RSP_DIAGNOSTICS": "0",
        "COST_PRIMITIVE_SCOPE": "rsp_compute",
        "CALIBRATION_AUTORUN_DELAY_MS": "1500",
        "BENCH_PI_LAT": "5",
        "BENCH_PI_PWD": "0",
        "BENCH_PI_PGS": "15",
        "BENCH_PI_RLS": "1",
    }
    parsed: dict[str, str] = {}
    for token in flags.split():
        key, sep, value = token.partition("=")
        if not sep or key in parsed:
            return False
        parsed[key] = value
    return all(parsed.get(key) == value for key, value in required.items())


def calibration_manifest_semantics(manifest: dict[str, Any] | None) -> bool:
    if manifest is None:
        return False
    return all((
        manifest.get("artifact_kind") == "tensor64_cost_primitives_rev4_physical_build",
        manifest.get("schema") == 17,
        manifest.get("cost_primitive_revision") == 4,
        manifest.get("cost_primitive_scope") == "rsp_compute",
        manifest.get("tracked_source_dirty") is False,
        manifest.get("u05_rsp_diagnostics") is False,
        manifest.get("calibration_eligible") is True,
        manifest.get("autorun_delay_ms") == 1500,
        manifest.get("pi_profile") == {"lat": 5, "pwd": 7, "pgs": 15, "rls": 1},
    ))


def calibration_extraction_complete(metadata: dict[str, Any]) -> bool:
    extraction = metadata.get("telemetry_extraction") or {}
    return (
        metadata.get("capture_state") == "archived"
        and extraction.get("complete") is True
        and extraction.get("validated") is True
        and extraction.get("partial") is False
        and extraction.get("salvage_only") is False
        and extraction.get("validation") == "validated-complete"
        and extraction.get("exit") == 0
    )


def calibration_hardware_profile(telemetry: str) -> bool:
    lines = telemetry.splitlines()
    profile_rows = [
        line for line in lines if line.startswith("T64BENCH,PI_PROFILE,")
    ]
    profile_metadata = [
        line for line in lines if line.startswith("META,hardware_profile_capture=")
    ]
    if len(profile_rows) != 1 or len(profile_metadata) != 1:
        return False
    fields = telemetry_fields(profile_rows[0])
    meta = telemetry_fields(profile_metadata[0], prefix_columns=1)
    return bool(fields and meta and all((
        fields.get("apply") == "passed",
        fields.get("actual_lat") == "5",
        fields.get("actual_pwd") == "7",
        fields.get("actual_pgs") == "15",
        fields.get("actual_rls") == "1",
        meta.get("hardware_profile_capture") == "runtime_registers_v2",
    )))


def calibration_diagnostics_off(telemetry: str) -> bool:
    lines = telemetry.splitlines()
    metadata = [line for line in lines if line.startswith("META,schema=")]
    if len(metadata) != 1:
        return False
    fields = telemetry_fields(metadata[0], prefix_columns=1)
    return bool(fields and all((
        fields.get("schema") == "17",
        fields.get("kind") == "cost_primitives",
        fields.get("u05_rsp_diagnostics") == "0",
        fields.get("cost_primitive_scope") in (None, "rsp_compute"),
    )) and not any(
        line.startswith("T64BENCH,U05_DIAGNOSTIC") for line in lines
    ))


def calibration_acceptance(
    *,
    rows: list[str],
    telemetry: str,
    metadata: dict[str, Any],
    manifest: dict[str, Any] | None,
    git_status_text: str | None,
) -> dict[str, bool]:
    """U05 calibration-grade acceptance criteria (mission section 16)."""
    flags = str(metadata.get("build_flags") or "")
    git_head = metadata.get("git_head")
    source_commit = manifest.get("source_commit") if manifest else None
    staged_ok, _ = (
        staged_manifest_integrity(manifest) if manifest else (False, "no manifest")
    )
    tracked_dirty = capture_tracked_dirty(git_status_text)
    repository_provenance = metadata.get("repository_provenance") or {}
    provenance_commands_succeeded = (
        repository_provenance.get("valid") is True
        and repository_provenance.get("git_head_exit") == 0
        and repository_provenance.get("git_status_exit") == 0
    )
    return {
        "rows_exactly_15": len(rows) == 15,
        "complete_feature_sample_matrix": calibration_row_matrix(rows),
        "boundary_rsp_vector_dot_compute_only": bool(rows)
        and all(
            (telemetry_fields(row) or {}).get("work_boundary")
            == "rsp_vector_dot_compute_only"
            for row in rows
        ),
        "numerical_verification": bool(rows)
        and all(
            (telemetry_fields(row) or {}).get("verify_match") == "1"
            for row in rows
        ),
        "diagnostics_off_in_telemetry": calibration_diagnostics_off(telemetry),
        "diagnostics_off_in_build_flags": calibration_build_flags(flags),
        "calibration_manifest_mode": calibration_manifest_semantics(manifest),
        "hardware_profile": calibration_hardware_profile(telemetry),
        "capture_provenance": (
            manifest is not None
            and source_commit is not None
            and git_head == source_commit
            and tracked_dirty is False
            and provenance_commands_succeeded
        ),
        "staged_artifact_hashes": staged_ok,
    }


def classify_capture(
    capture_dir: Path, *, mode: str = "diagnostic"
) -> dict[str, Any]:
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
    manifest: dict[str, Any] | None = None
    if MANIFEST.is_file():
        try:
            manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            manifest = None
    if mode == "calibration" and manifest is None:
        raise LoopError("calibration classify requires a staged calibration manifest")
    expected_build_id = manifest.get("rom_build_id") if manifest else None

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

    calibration_eligible = False
    checks: dict[str, bool] | None = None
    if complete:
        if mode == "calibration":
            state = "complete-calibration"
            action = "remote-rerunnable"
            reason = "all 15 calibration rows completed; awaiting acceptance checks"
        else:
            state = "complete-diagnostic"
            action = "remote-rerunnable"
            reason = (
                "all 15 diagnostic rows completed; "
                "rebuild diagnostics off before calibration"
            )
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
        reason = (
            "capture cannot be proven to belong to the staged "
            f"{mode} ROM"
        )
    elif not build_id_matches:
        state = "stale-rom-capture"
        action = "manual-reset-needed"
        reason = (
            "capture build ID does not match the staged "
            f"{mode} ROM"
        )

    if mode == "calibration":
        status_path = capture_dir / "git-status.txt"
        git_status_text = (
            status_path.read_text(encoding="utf-8", errors="replace")
            if status_path.is_file()
            else None
        )
        checks = {
            "strict_complete": complete and calibration_extraction_complete(metadata),
            **calibration_acceptance(
                rows=rows,
                telemetry=telemetry,
                metadata=metadata,
                manifest=manifest,
                git_status_text=git_status_text,
            ),
        }
        if state == "complete-calibration":
            failed = sorted(name for name, ok in checks.items() if not ok)
            if failed:
                state = "calibration-acceptance-failed"
                action = "remote-rerunnable"
                reason = (
                    "calibration acceptance failed: " + ", ".join(failed)
                )
            else:
                calibration_eligible = True
                action = "remote-rerunnable"
                reason = (
                    "calibration-grade capture accepted: 15 verified rows, "
                    "diagnostics off, provenance and profile checks passed"
                )

    return {
        "state": state,
        "mode": mode,
        "next_action": action,
        "reason": reason,
        "capture_dir": str(capture_dir),
        "rom_build_id": association.get("rom_build_id"),
        "rom_association_verified": association.get("verified") is True,
        "telemetry_validation": extraction.get("validation"),
        "cost_row_count": len(rows),
        "live_checkpoint": live,
        "live_phase": live_phase,
        "calibration_eligible": calibration_eligible,
        "calibration_checks": checks,
    }


def latest_capture() -> Path:
    matches = sorted(
        [
            path
            for pattern in ("*-u05-loop-*", "*-u05-calib-*")
            for path in CAPTURE_ROOT.glob(pattern)
        ],
        key=lambda path: path.stat().st_mtime,
    )
    if not matches:
        raise LoopError("no U05 loop captures found")
    return matches[-1]


def physical_run(*, quiet_seconds: float, mode: str = "diagnostic") -> dict[str, Any]:
    guard()
    if not tracked_clean():
        raise LoopError("physical loop requires a tracked-clean repository")
    config = MODE_CONFIG[mode]
    manifest = verify_manifest(mode)
    if quiet_seconds < config["min_quiet_seconds"]:
        raise LoopError(
            f"{mode} quiet window must be at least "
            f"{config['min_quiet_seconds']} seconds"
        )
    calibration = mode == "calibration"

    stamp = dt.datetime.now().astimezone().strftime("%Y%m%d-%H%M%S")
    label = f"{config['label_prefix']}-{manifest['source_commit'][:7]}-{stamp}"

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
            "mode": mode,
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
                f"U05_RSP_DIAGNOSTICS={config['rsp_diagnostics_env']} "
                "COST_PRIMITIVE_SCOPE=rsp_compute "
                f"CALIBRATION_AUTORUN_DELAY_MS={config['autorun_delay_ms']} "
                "BENCH_PI_LAT=40 BENCH_PI_PWD=0 BENCH_PI_PGS=15 BENCH_PI_RLS=0"
            ),
            "--expansion-pak",
            "present",
            "--notes",
            (
                (
                    "U05 calibration-grade candidate; diagnostics OFF. "
                    if calibration
                    else "U05 tight-loop diagnostic only; not calibration eligible. "
                )
                + f"Host remained quiet for {quiet_seconds:.1f}s after upload/reboot."
            ),
        ]
    )
    sys.stdout.write(capture.stdout)
    sys.stderr.write(capture.stderr)
    if capture.returncode:
        return {
            "state": "capture-failed",
            "mode": mode,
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
    return classify_capture(capture_dir, mode=mode)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    prepare_parser = sub.add_parser("prepare")
    prepare_parser.add_argument(
        "--calibration",
        action="store_true",
        help="build with diagnostics off (calibration-eligible manifest)",
    )

    classify = sub.add_parser("classify")
    classify.add_argument("capture_dir", nargs="?", type=Path)
    classify.add_argument(
        "--calibration",
        action="store_true",
        help="classify against the staged calibration manifest",
    )

    run_parser = sub.add_parser("run")
    run_parser.add_argument(
        "--ack-n64-powered-on",
        action="store_true",
        help="required before any physical upload/capture",
    )
    run_parser.add_argument("--quiet-seconds", type=float, default=3.0)
    run_parser.add_argument(
        "--calibration",
        action="store_true",
        help="run the staged calibration build (diagnostics off)",
    )

    args = parser.parse_args()
    mode = select_mode(getattr(args, "calibration", False))
    if args.command == "prepare":
        result = prepare(mode)
    elif args.command == "classify":
        result = classify_capture(
            args.capture_dir or latest_capture(), mode=mode
        )
    else:
        if not args.ack_n64_powered_on:
            raise LoopError("refusing hardware run without --ack-n64-powered-on")
        result = physical_run(quiet_seconds=args.quiet_seconds, mode=mode)

    print(json.dumps(result, indent=2, sort_keys=True))
    if result.get("next_action") == "manual-reset-needed":
        return 3
    if result.get("state") in {
        "upload-failed",
        "capture-failed",
        "calibration-acceptance-failed",
    }:
        return 2
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except LoopError as exc:
        sys.stderr.write(f"U05 LOOP ERROR: {exc}\n")
        raise SystemExit(2)
