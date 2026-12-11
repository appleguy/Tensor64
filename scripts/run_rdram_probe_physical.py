#!/usr/bin/env python3
"""Strict HIL runner for identified stock and one-field RAS RDRAM probes.

Guard check -> sc64_session (lock, preflight, AUX-reboot teardown) -> upload ->
create and sync a UUID-marked raw USB artifact before listening -> stream child
bytes unchanged to usb_raw.bin and a separate timestamped usb_log.txt display.
Every physical invocation requires a committed build receipt for its identified
probe, exact ROM, canonical completion prefix, and private output path before
the repository guard or SC64 session. Tick predictions are optional offline comparisons.
Operator-run only; never run from a worker.
Existing diagnostic captures remain readable through their offline parsers;
the legacy-diagnostic acquisition scope is disabled.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import hashlib
import importlib.util
import io
import json
import math
import os
import platform
import queue
import re
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import sc64_live as live  # noqa: E402
from sc64_lock import sc64_session  # noqa: E402

PT = ZoneInfo("America/Los_Angeles")
STOCK_SCHEMA = "t64_rdram_probe_run_meta_v2"
ROM_SDRAM_ADDRESS = 0
RAS_WRITE_BUILD_SCHEMA = "t64_rdram_ras_write_build_receipt_v3"
RAS_WRITE_RUN_SCHEMA = "t64_rdram_ras_write_run_meta_v2"
RAS_WRITE_ROM_MARKER = b"t64_rdram_ras_probe_v6"
RAS_WRITE_ROM_MARKERS = (b"t64_rdram_ras_probe_v4", b"t64_rdram_ras_probe_v5", RAS_WRITE_ROM_MARKER)
RAS_WRITE_DONE_PREFIX = "T64RAS,DONE"
GEOMETRY_BUILD_SCHEMA = "t64_rdram_geometry_build_v1"
GEOMETRY_RUN_SCHEMA = "t64_rdram_geometry_run_meta_v1"
GEOMETRY_ROM_MARKER = b"t64_rdram_geometry_probe_v1"
GEOMETRY_DONE_PREFIX = "T64RDGEO,DONE"
ROWPAIR_BUILD_SCHEMA = "t64_rdram_rowpair_build_receipt_v1"
ROWPAIR_RUN_SCHEMA = "t64_rdram_rowpair_run_meta_v1"
ROWPAIR_ROM_MARKER = b"t64_rdram_rowpair_probe_v1"
ROWPAIR_DONE_PREFIX = "T64RDRAMROWPAIR,DONE,status=passed"
ROWPAIR_AUX_IDLE = "T64RDRAMROWPAIR,AUX_IDLE,ready=1"
PAK_RAS_ROWPAIR_BUILD_SCHEMA = "t64_rdram_pak_ras_rowpair_build_receipt_v1"
PAK_RAS_ROWPAIR_RUN_SCHEMA = "t64_rdram_pak_ras_rowpair_run_meta_v1"
PAK_RAS_ROWPAIR_ROM_MARKER = b"t64_rdram_pak_ras_rowpair_v1"
PAK_RAS_ROWPAIR_DONE_PREFIX = "T64RAS,DONE,status=passed"
PAK_RAS_ROWPAIR_AUX_IDLE = "T64RAS,AUX_IDLE,ready=1"
PAK_RAS_ROWPAIR_SOURCE_FILES = (
    "benchmarks/n64/rdram_pak_ras_rowpair_probe/README.md",
    "benchmarks/n64/rdram_pak_ras_rowpair_probe/Makefile",
    "benchmarks/n64/rdram_pak_ras_rowpair_probe/main.c",
    "benchmarks/n64/rdram_pak_ras_rowpair_probe/gen_cases.py",
    "benchmarks/n64/rdram_pak_ras_rowpair_probe/probe_contract.py",
    "benchmarks/n64/rdram_pak_ras_rowpair_probe/verify_capture.py",
    "benchmarks/n64/rdram_pak_ras_rowpair_probe/test_probe.py",
    "benchmarks/n64/rdram_pak_ras_rowpair_probe/dry_run.py",
    "benchmarks/n64/rdram_pak_ras_rowpair_probe/write_build_receipt.py",
    "benchmarks/n64/rdram_pak_ras_rowpair_probe/preregistration.json",
    "benchmarks/n64/rdram_ras_probe/main.c",
    "benchmarks/n64/rdram_ras_probe/record_format.h",
    "benchmarks/n64/rdram_ras_probe/t64_stack_entry.S",
    "benchmarks/n64/crash_recovery.c",
    "benchmarks/n64/crash_recovery.h",
    "benchmarks/n64/sc64aux.c",
    "benchmarks/n64/sc64aux.h",
    "scripts/run_rdram_probe_physical.py",
)
CPU_PIPELINE_BUILD_SCHEMA = "t64_cpu_pipeline_ident_build_v1"
CPU_PIPELINE_RUN_SCHEMA = "t64_cpu_pipeline_ident_run_v1"
CPU_PIPELINE_ROM_MARKER = b"t64_cpu_pipeline_ident_v1"
CPU_PIPELINE_DONE_PREFIX = "T64CPU,DONE,samples=1848,errors=0,crc32="
CPU_PIPELINE_SOURCE_FILES = (
    "benchmarks/n64/cpu_pipeline_ident_probe/Makefile",
    "benchmarks/n64/cpu_pipeline_ident_probe/README.md",
    "benchmarks/n64/cpu_pipeline_ident_probe/freeze_predictions.py",
    "benchmarks/n64/cpu_pipeline_ident_probe/gen_probe.py",
    "benchmarks/n64/cpu_pipeline_ident_probe/main.c",
    "benchmarks/n64/cpu_pipeline_ident_probe/measure.S",
    "benchmarks/n64/cpu_pipeline_ident_probe/test_probe.py",
    "benchmarks/n64/cpu_pipeline_ident_probe/verify_capture.py",
    "benchmarks/n64/cpu_pipeline_ident_probe/write_build_receipt.py",
    "benchmarks/n64/crash_recovery.c",
    "benchmarks/n64/crash_recovery.h",
    "benchmarks/n64/sc64aux.c",
    "benchmarks/n64/sc64aux.h",
)
RSP_PAIRING_BUILD_SCHEMA = "t64_rsp_pairing_build_receipt_v1"
RSP_PAIRING_RUN_SCHEMA = "t64_rsp_pairing_ident_run_v1"
RSP_PAIRING_ROM_MARKER = b"t64_rsp_pairing_ident_v1"
RSP_PAIRING_DONE_PREFIX = "T64RSPPAIR,DONE,status=passed,pairs=1078,rows=2156,crc32="
RSP_PAIRING_TERMINAL_MARKER = (
    "T64RSPPAIR,DONE,status=passed,pairs=1078,rows=2156,crc32=<8 lower hex>"
)
Q6_BUILD_SCHEMA = "tensor64.q6-integrated-build.v1"
Q6_RUN_SCHEMA = "tensor64.q6-integrated-run.v1"
Q6_DECODED_REUSE_BUILD_SCHEMA = "tensor64.q6-decoded-reuse-build.v1"
Q6_DECODED_REUSE_RUN_SCHEMA = "tensor64.q6-decoded-reuse-run.v1"
Q6_ROM_MARKER = b"T64QI,START"
Q6_DONE_PREFIX = "T64QI,DONE"
TIMING_LADDER_BUILD_SCHEMA = "t64_rdram_timing_ladder_build_receipt_v1"
TIMING_LADDER_RUN_SCHEMA = "t64_rdram_timing_ladder_run_meta_v1"
TIMING_LADDER_ROM_MARKER = b"t64_rdram_timing_ladder_probe_v1"
TIMING_LADDER_DONE_PREFIX = "T64LADDER,DONE"
TIMING_LADDER_PRIVATE_ROOT = Path("/Volumes/Vault/Agentic/Tensor64/working/rdram_timing_sprint")
TIMING_LADDER_SOURCE_PATHS = (
    "benchmarks/n64/rdram_ras_probe/Makefile",
    "benchmarks/n64/rdram_ras_probe/main.c",
    "benchmarks/n64/rdram_ras_probe/timing_ladder.c",
    "benchmarks/n64/rdram_ras_probe/record_format.h",
    "benchmarks/n64/rdram_ras_probe/t64_stack_entry.S",
    "benchmarks/n64/gen_pi_payload.py",
    "benchmarks/n64/crash_recovery.c",
    "benchmarks/n64/crash_recovery.h",
    "benchmarks/n64/hardware_telemetry.h",
    "benchmarks/n64/sc64aux.c",
    "benchmarks/n64/sc64aux.h",
    "scripts/build_rdram_timing_ladder.go",
    "scripts/build_rdram_timing_ladder_test.go",
    "scripts/run_rdram_probe_physical.py",
    "scripts/verify_rdram_timing_ladder.py",
    "scripts/test_rdram_timing_ladder.py",
    "scripts/sc64_live.py",
    "scripts/sc64_lock.py",
    "scripts/sc64_aux_control.py",
    "benchmarks/n64/rdram_ras_probe/test_record_format.c",
    "benchmarks/n64/rdram_ras_probe/test_ras_write_runner.py",
    "benchmarks/n64/rdram_ras_probe/verify_capture.py",
    "benchmarks/n64/rdram_ras_probe/test_verify_capture.py",
    "docs/research_notes/2026-10-29_rdram_pak_slow_control_spec_v1.md",
    "docs/research_notes/2026-10-29_ri_refresh_clean_52_to_51_spec_v1.md",
    "docs/research_notes/2026-12-11_rdram_chip2_confirmation_spec_v1.md",
)
Q6_DONE_LINE_RE = re.compile(
    r"T64QI,DONE,build=([0-9a-f]{64}),token=([0-9a-f]{16}),"
    r"ok=1,cases=672,bytes=581128,saved=1"
)
Q6_START_LINE_RE = re.compile(r"T64QI,START,build=([0-9a-f]{64}),token=([0-9a-f]{16})")
Q6_CAPTURE_TIMEOUT_SECONDS = 900.0
Q6_CAPTURE_OFFSET = 0x00200000
Q6_CAPTURE_BYTES = 581128
Q6_MAILBOX_BYTES = 32
Q6_PRIVATE_SUBDIR = Path("working/physical-sc64/q6-integrated-SCO-168")
Q6_DECODED_REUSE_BUILD_DIR = Path("/Volumes/Vault/Agentic/Tensor64/working/q6_decoded_reuse")
Q6_DECODED_REUSE_PRIVATE_SUBDIR = Path("working/physical-sc64/q6-decoded-reuse")
Q6_HELPER_FILES = (
    "scripts/run_rdram_probe_physical.py",
    "scripts/sc64_live.py",
    "scripts/sc64_lock.py",
    "scripts/sc64_aux_control.py",
    "scripts/check_upstream_main_only.sh",
    "benchmarks/n64/q6_integrated_probe/build.py",
    "benchmarks/n64/q6_integrated_probe/dry_run.py",
    "benchmarks/n64/q6_integrated_probe/verify_capture.py",
    "benchmarks/n64/q6_integrated_probe/state_comparator.py",
)
RSP_PAIRING_SOURCE_FILES = (
    "benchmarks/n64/rsp_pairing_ident_probe/.gitignore",
    "benchmarks/n64/rsp_pairing_ident_probe/Makefile",
    "benchmarks/n64/rsp_pairing_ident_probe/README.md",
    "benchmarks/n64/rsp_pairing_ident_probe/freeze_predictions.py",
    "benchmarks/n64/rsp_pairing_ident_probe/gen_cases.py",
    "benchmarks/n64/rsp_pairing_ident_probe/isa.py",
    "benchmarks/n64/rsp_pairing_ident_probe/main.c",
    "benchmarks/n64/rsp_pairing_ident_probe/oracle.py",
    "benchmarks/n64/rsp_pairing_ident_probe/predictions.frozen.json",
    "benchmarks/n64/rsp_pairing_ident_probe/preregistration.md",
    "benchmarks/n64/rsp_pairing_ident_probe/recovery.c",
    "benchmarks/n64/rsp_pairing_ident_probe/test_build_receipt.py",
    "benchmarks/n64/rsp_pairing_ident_probe/test_oracle.py",
    "benchmarks/n64/rsp_pairing_ident_probe/test_verify_capture.py",
    "benchmarks/n64/rsp_pairing_ident_probe/verify_capture.py",
    "benchmarks/n64/rsp_pairing_ident_probe/write_build_receipt.py",
)
ROWPAIR_SOURCE_FILES = (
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
# Existing committed stock/RAS receipts bind the pre-dispatch runner bytes. Keep
# those exact builds usable after this additive receipt-dispatch change.
LEGACY_PHYSICAL_RUNNER_SHA256 = frozenset({
    "b757771d4c8bda5d4cda27f9270245dcf476a106c7ce44c0c7f4b928bbaf5f36",
})
RAS_TERMINAL_SUFFIX_TIMEOUT_SECONDS = 3.0
RUNNER_SESSION_HEADER_PREFIX = b"T64RUNNER,SESSION,id="
RUNNER_SESSION_ID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}")
RAS_WRITE_SOURCE_PATHS = (
    "benchmarks/n64/rdram_ras_probe/Makefile",
    "benchmarks/n64/rdram_ras_probe/main.c",
    "benchmarks/n64/rdram_ras_probe/record_format.h",
    "benchmarks/n64/rdram_ras_probe/t64_stack_entry.S",
    "benchmarks/n64/gen_pi_payload.py",
    "benchmarks/n64/crash_recovery.c",
    "benchmarks/n64/crash_recovery.h",
    "benchmarks/n64/sc64aux.c",
    "benchmarks/n64/sc64aux.h",
    "scripts/build_rdram_ras_timing_write.go",
    "scripts/run_rdram_probe_physical.py",
    "scripts/sc64_live.py",
    "scripts/sc64_lock.py",
    "scripts/sc64_aux_control.py",
)
STOCK_ROM_MARKER = b"rom=t64_rdram_stock_probe_v2"
STOCK_ROM_SIGNATURES = (STOCK_ROM_MARKER, b"t64_rdram_stock_probe_v2", b"T64RDRAMSTOCK,")
STOCK_TICK_CLASS = "SIM-TICK-PHYS-CALIBRATED"
STOCK_TICK_STATUS = "frozen"
STOCK_TICK_ENTRYPOINT = "codesign/event_sim/rdram_probe_tick.py"
STOCK_TICK_MODULE = "codesign.event_sim.rdram_probe_tick"
MAX_HELDOUT_MAX_RELATIVE_ERROR = 0.10
MAX_PREDICTION_RELATIVE_WIDTH = 0.40
PRIVATE_ROOT = Path("/Volumes/NVM/Tensor64-Private").resolve()
STOCK_CASE_METRICS = {
    "loop_control": "median_raw_count_ticks_per_operation",
    "row_hit": "median_overhead_subtracted_count_ticks_per_operation",
    "row_miss": "median_overhead_subtracted_count_ticks_per_operation",
    "cached_fill": "median_raw_count_ticks_per_operation",
    "uncached_seq_read": "median_raw_count_ticks_per_operation",
    "uncached_seq_write": "median_raw_count_ticks_per_operation",
    "pi_to_rdram": "median_raw_count_ticks_per_operation",
    "sp_rdram_to_dmem": "median_raw_count_ticks_per_operation",
    "sp_dmem_to_rdram": "median_raw_count_ticks_per_operation",
}


class StockPreflightError(ValueError):
    """The stock probe lacks a valid identity-bound build or capture path."""


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def git_output(args: list[str], *, check: bool = True) -> tuple[str, int]:
    cp = subprocess.run(["git", *args], cwd=ROOT, text=True,
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if check and cp.returncode:
        raise StockPreflightError(f"cannot verify stock build provenance with git {args[0]}: {cp.stdout.strip()}")
    return cp.stdout.strip(), cp.returncode


def _git_file_bytes(revision: str, repo_path: str) -> bytes:
    cp = subprocess.run(["git", "show", f"{revision}:{repo_path}"], cwd=ROOT,
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if cp.returncode:
        raise StockPreflightError(f"cannot read committed source {repo_path} at {revision}: "
                                  f"{cp.stderr.decode('utf-8', errors='replace').strip()}")
    return cp.stdout


def _receipt_runner_bytes(receipt: dict, source_commit: str, current_runner_sha256: str) -> bytes:
    """Return the runner bytes pinned by a build receipt, including known additive legacy pins."""
    runner_path = "scripts/run_rdram_probe_physical.py"
    receipt_path = receipt.get("physical_runner_path")
    receipt_sha = receipt.get("physical_runner_sha256")
    if receipt_path != runner_path or not _is_sha256(receipt_sha):
        raise StockPreflightError("build receipt has no valid physical runner path/SHA-256")
    if receipt_sha == current_runner_sha256:
        checkout_runner = ROOT / runner_path
        return checkout_runner.read_bytes() if checkout_runner.is_file() else Path(__file__).resolve().read_bytes()
    if receipt_sha not in LEGACY_PHYSICAL_RUNNER_SHA256:
        raise StockPreflightError("build receipt physical runner SHA-256 does not match this runner")
    pinned = _git_file_bytes(source_commit, runner_path)
    if hashlib.sha256(pinned).hexdigest() != receipt_sha:
        raise StockPreflightError("legacy physical runner SHA-256 does not match its committed source revision")
    return pinned


def _is_sha256(value: object) -> bool:
    return (isinstance(value, str) and len(value) == 64 and
            all(char in "0123456789abcdef" for char in value.lower()))


def _is_git_commit(value: object) -> bool:
    return (isinstance(value, str) and len(value) == 40 and
            all(char in "0123456789abcdef" for char in value.lower()))


def _read_json_object(path: Path, label: str) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise StockPreflightError(f"cannot read {label}: {exc}") from exc
    if not isinstance(value, dict):
        raise StockPreflightError(f"{label} must be a JSON object")
    return value


def _repo_relpath(value: object, label: str) -> tuple[Path, str]:
    if not isinstance(value, str) or not value:
        raise StockPreflightError(f"{label} path is missing")
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    try:
        resolved = path.resolve()
        rel = resolved.relative_to(ROOT).as_posix()
    except (OSError, ValueError) as exc:
        raise StockPreflightError(f"{label} must be inside the Tensor64 repository") from exc
    return resolved, rel


def _committed_artifact(path_value: object, expected_sha: object, label: str,
                        ancestor: str) -> tuple[Path, str, str]:
    path, rel = _repo_relpath(path_value, label)
    if not _is_sha256(expected_sha):
        raise StockPreflightError(f"{label} has no valid SHA-256")
    if not path.is_file() or file_sha256(path) != expected_sha:
        raise StockPreflightError(f"{label} is missing or its SHA-256 differs")
    _, tracked_rc = git_output(["ls-files", "--error-unmatch", "--", rel], check=False)
    if tracked_rc:
        raise StockPreflightError(f"{label} is not committed")
    dirty, dirty_rc = git_output(["status", "--porcelain", "--untracked-files=all", "--", rel], check=False)
    if dirty_rc or dirty:
        raise StockPreflightError(f"{label} has uncommitted changes")
    revision, revision_rc = git_output(["log", "-1", "--format=%H", "--", rel], check=False)
    if revision_rc or not _is_git_commit(revision):
        raise StockPreflightError(f"cannot identify the committed revision for {label}")
    _, ancestor_rc = git_output(["merge-base", "--is-ancestor", revision, ancestor], check=False)
    if ancestor_rc:
        raise StockPreflightError(f"{label} commit does not precede the build source commit")
    return path, rel, revision


def _evidence_file(record: object, label: str) -> tuple[str, str]:
    if not isinstance(record, dict):
        raise StockPreflightError(f"{label} evidence record must be an object")
    path_value = record.get("path")
    digest = record.get("sha256")
    if not isinstance(path_value, str) or not path_value or not _is_sha256(digest):
        raise StockPreflightError(f"{label} evidence needs a path and SHA-256")
    path = Path(path_value).expanduser()
    if not path.is_absolute():
        path = ROOT / path
    try:
        resolved = path.resolve()
    except OSError as exc:
        raise StockPreflightError(f"{label} evidence path cannot be resolved") from exc
    try:
        resolved.relative_to(PRIVATE_ROOT)
    except ValueError as exc:
        raise StockPreflightError(f"{label} evidence must remain under Tensor64-Private") from exc
    rel = str(resolved)
    if not resolved.is_file() or file_sha256(resolved) != digest:
        raise StockPreflightError(f"{label} evidence is missing or its SHA-256 differs: {rel}")
    return rel, digest


def _positive_finite(value: object) -> bool:
    return (not isinstance(value, bool) and isinstance(value, (int, float)) and
            math.isfinite(value) and value > 0)


def _is_ancestor(ancestor: str, descendant: str) -> bool:
    _, rc = git_output(["merge-base", "--is-ancestor", ancestor, descendant], check=False)
    return rc == 0


def _require_private_path(path: Path, label: str) -> Path:
    resolved = path.expanduser().resolve()
    private_root = PRIVATE_ROOT.expanduser().resolve()
    try:
        resolved.relative_to(private_root)
    except ValueError as exc:
        raise StockPreflightError(f"{label} must remain under Tensor64-Private") from exc
    return resolved


def _is_relative_to(path: Path, root: Path) -> bool:
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def validate_stock_build_receipt(receipt: dict, receipt_path: Path, *, rom_path: Path,
                                 rom_sha256: str, runner_sha256: str,
                                 output_path: Path) -> dict:
    """Validate stock build and case identity without requiring any prediction."""
    if receipt.get("schema") != "t64_rdram_stock_build_receipt_v1":
        raise StockPreflightError("physical acquisition requires the stock RDRAM build receipt schema")
    if receipt.get("dirty_sources") is not False:
        raise StockPreflightError("physical acquisition requires a clean committed build")
    source_commit = receipt.get("source_commit_full")
    if not _is_git_commit(source_commit):
        raise StockPreflightError("build receipt has no valid full source commit")
    _, ancestor_rc = git_output(["merge-base", "--is-ancestor", source_commit, "HEAD"], check=False)
    if ancestor_rc:
        raise StockPreflightError("build source commit is not an ancestor of the current repository commit")
    pinned_runner_bytes = _receipt_runner_bytes(receipt, source_commit, runner_sha256)
    source_paths = receipt.get("source_paths")
    source_digest = receipt.get("source_sha256")
    if (not isinstance(source_paths, list) or not source_paths or
            any(not isinstance(path, str) or not path for path in source_paths) or
            len(set(source_paths)) != len(source_paths) or not _is_sha256(source_digest)):
        raise StockPreflightError("build receipt has no valid source path/digest inventory")
    digest = hashlib.sha256()
    for source_name in sorted(source_paths):
        source_path, source_rel = _repo_relpath(source_name, "build source")
        if source_rel != source_name or not source_path.is_file():
            raise StockPreflightError(f"build source path is missing or non-canonical: {source_name}")
        _, tracked_rc = git_output(["ls-files", "--error-unmatch", "--", source_rel], check=False)
        dirty, dirty_rc = git_output(
            ["status", "--porcelain", "--untracked-files=all", "--", source_rel], check=False)
        if tracked_rc or dirty_rc or dirty:
            raise StockPreflightError(f"build source is untracked or modified: {source_rel}")
        source_bytes = (pinned_runner_bytes if source_rel == "scripts/run_rdram_probe_physical.py"
                        else source_path.read_bytes())
        digest.update(source_rel.encode() + b"\0" + source_bytes + b"\0")
    if digest.hexdigest() != source_digest:
        raise StockPreflightError("current committed build sources differ from the receipt digest")

    receipt_path = _require_private_path(receipt_path, "build receipt")
    rom_path = _require_private_path(rom_path, "stock ROM")
    _require_private_path(output_path, "capture output")
    if not receipt_path.is_file():
        raise StockPreflightError("stock build receipt is missing")
    recorded_rom = Path(str(receipt.get("rom", ""))).expanduser()
    if not recorded_rom.is_absolute():
        recorded_rom = receipt_path.parent / recorded_rom
    recorded_rom = recorded_rom.resolve()
    try:
        rom_bytes = int(receipt.get("rom_bytes", -1))
    except (TypeError, ValueError) as exc:
        raise StockPreflightError("build receipt ROM size is invalid") from exc
    if (recorded_rom != rom_path or receipt.get("rom_sha256") != rom_sha256 or
            not _is_sha256(rom_sha256) or not rom_path.is_file() or
            file_sha256(rom_path) != rom_sha256 or rom_bytes != rom_path.stat().st_size):
        raise StockPreflightError("build receipt does not match the clean ROM path, SHA-256, and size")
    if not _is_sha256(runner_sha256):
        raise StockPreflightError("current physical runner SHA-256 is invalid")

    case_path = receipt_path.parent / "case_list.json"
    try:
        case_list = json.loads(case_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise StockPreflightError(f"cannot read stock build case list: {exc}") from exc
    if not isinstance(case_list, dict):
        raise StockPreflightError("stock build case list must be a JSON object")
    case_hash = hashlib.sha256(json.dumps(case_list, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    cases = case_list.get("cases")
    if (case_list.get("schema") != "t64_rdram_stock_cases_v1" or
            not isinstance(cases, list) or not cases or
            len(cases) != receipt.get("case_count") or
            receipt.get("case_list_sha256") != case_hash):
        raise StockPreflightError("stock build receipt does not bind a complete case_list.json")
    names = [case.get("name") for case in cases if isinstance(case, dict)]
    if (len(names) != len(cases) or any(not isinstance(name, str) or not name for name in names) or
            len(set(names)) != len(names)):
        raise StockPreflightError("stock build case list has invalid or duplicate case names")
    return {
        "build_id": receipt.get("build_id"),
        "source_commit_full": source_commit,
        "case_list_sha256": case_hash,
        "case_count": len(cases),
    }


def validate_ras_write_build_receipt(receipt: dict, receipt_path: Path, *, rom_path: Path,
                                     rom_sha256: str, runner_sha256: str,
                                     output_path: Path) -> dict:
    """Validate the one-field Pak RAS candidate build before entering the SC64 path."""
    if receipt.get("schema") != RAS_WRITE_BUILD_SCHEMA:
        raise StockPreflightError("physical RAS write acquisition requires the RAS build receipt schema")
    if receipt.get("dirty_sources") is not False:
        raise StockPreflightError("RAS write build requires clean committed sources")
    source_commit = receipt.get("source_commit_full")
    if not _is_git_commit(source_commit):
        raise StockPreflightError("RAS write build receipt has no valid full source commit")
    _, ancestor_rc = git_output(["merge-base", "--is-ancestor", source_commit, "HEAD"], check=False)
    if ancestor_rc:
        raise StockPreflightError("RAS write build source commit is not an ancestor of the current repository")
    pinned_runner_bytes = _receipt_runner_bytes(receipt, source_commit, runner_sha256)

    source_paths = receipt.get("source_paths")
    source_digest = receipt.get("source_sha256")
    if (not isinstance(source_paths, list) or
            any(not isinstance(path, str) or not path for path in source_paths) or
            len(set(source_paths)) != len(source_paths) or
            tuple(sorted(source_paths)) != tuple(sorted(RAS_WRITE_SOURCE_PATHS)) or
            not _is_sha256(source_digest)):
        raise StockPreflightError("RAS write build receipt has an invalid source inventory")
    digest = hashlib.sha256()
    for source_name in sorted(source_paths):
        source_path, source_rel = _repo_relpath(source_name, "RAS write build source")
        if source_rel != source_name or not source_path.is_file():
            raise StockPreflightError(f"RAS write source is missing or non-canonical: {source_name}")
        _, tracked_rc = git_output(["ls-files", "--error-unmatch", "--", source_rel], check=False)
        dirty, dirty_rc = git_output(
            ["status", "--porcelain", "--untracked-files=all", "--", source_rel], check=False)
        if tracked_rc or dirty_rc or dirty:
            raise StockPreflightError(f"RAS write source is untracked or modified: {source_rel}")
        source_bytes = (pinned_runner_bytes if source_rel == "scripts/run_rdram_probe_physical.py"
                        else source_path.read_bytes())
        digest.update(source_rel.encode() + b"\0" + source_bytes + b"\0")
    if digest.hexdigest() != source_digest:
        raise StockPreflightError("current committed RAS write sources differ from the build receipt digest")

    receipt_path = _require_private_path(receipt_path, "RAS write build receipt")
    rom_path = _require_private_path(rom_path, "RAS write ROM")
    _require_private_path(output_path, "capture output")
    recorded_rom = Path(str(receipt.get("rom", ""))).expanduser()
    if not recorded_rom.is_absolute():
        recorded_rom = receipt_path.parent / recorded_rom
    recorded_rom = recorded_rom.resolve()
    try:
        rom_bytes = int(receipt.get("rom_bytes", -1))
    except (TypeError, ValueError) as exc:
        raise StockPreflightError("RAS write ROM size is invalid") from exc
    if (recorded_rom != rom_path or not _is_sha256(rom_sha256) or
            receipt.get("rom_sha256") != rom_sha256 or not rom_path.is_file() or
            file_sha256(rom_path) != rom_sha256 or rom_bytes != rom_path.stat().st_size):
        raise StockPreflightError("RAS write receipt does not match the clean ROM path, SHA-256, and size")
    if RAS_WRITE_ROM_MARKER not in rom_path.read_bytes():
        raise StockPreflightError("RAS write ROM identity marker is missing")

    build_id = receipt.get("build_id")
    if not isinstance(build_id, str) or not build_id or build_id.encode() not in rom_path.read_bytes():
        raise StockPreflightError("RAS write build ID is absent from the ROM image")
    if not _is_sha256(runner_sha256):
        raise StockPreflightError("current physical runner SHA-256 is invalid")
    config = receipt.get("configuration")
    expected_config = {
        "pak": True,
        "read_only": False,
        "single_candidate": True,
        "field": "explicit_restore",
        "boot_fields": [1, 7, 10, 4],
        "stage_sense_fields": [1, 2, 10, 4],
        "stage_irest_fields": [1, 2, 2, 4],
        "before_fields": [1, 2, 2, 4],
        "after_fields": [1, 2, 2, 2],
        "selectors": [0, 2, 4, 6],
        "stage_sense_selector": 4,
        "stage_irest_selector": 4,
        "candidate_selector": 4,
        "coupled_selectors": [4, 6],
        "recovery_selector": 0,
        "count_hz": 46875000,
        "reps_full": 7,
        "retention_policy": "new_candidate_only",
        "candidate_dwell_ms": [1000, 10000, 60000],
        "boot_control_dwell_ms": [],
        "stage_dwell_ms": [],
    }
    if config != expected_config:
        raise StockPreflightError("RAS write receipt does not describe the authorized single-field candidate")

    artifact_paths: dict[str, Path] = {}
    for label, path_key, sha_key, bytes_key in (
        ("RAS write ELF", "elf_path", "elf_sha256", "elf_bytes"),
        ("RAS write link map", "map_path", "map_sha256", "map_bytes"),
        ("RAS write symbol manifest", "symbols_path", "symbols_sha256", "symbols_bytes"),
    ):
        path = _require_private_path(Path(str(receipt.get(path_key, ""))), label)
        if not _is_sha256(receipt.get(sha_key)) or not path.is_file() or file_sha256(path) != receipt.get(sha_key):
            raise StockPreflightError(f"{label} is missing or its SHA-256 differs")
        try:
            size = int(receipt.get(bytes_key, -1))
        except (TypeError, ValueError) as exc:
            raise StockPreflightError(f"{label} size is invalid") from exc
        if size != path.stat().st_size:
            raise StockPreflightError(f"{label} size differs from the receipt")
        artifact_paths[label] = path

    symbols = _read_json_object(artifact_paths["RAS write symbol manifest"], "RAS write symbol manifest")
    symbol_rows = symbols.get("symbols")
    if symbols.get("schema") != "t64_rdram_link_symbols_v1" or not isinstance(symbol_rows, dict):
        raise StockPreflightError("RAS write symbol manifest has the wrong schema")

    def symbol(name: str) -> tuple[int, int]:
        row = symbol_rows.get(name)
        if not isinstance(row, dict) or not isinstance(row.get("address"), str):
            raise StockPreflightError(f"RAS write link map is missing symbol {name}")
        try:
            address = int(row["address"], 16)
            size = int(row.get("size", 0))
        except (TypeError, ValueError) as exc:
            raise StockPreflightError(f"RAS write link-map symbol {name} is invalid") from exc
        return address & 0x1FFFFFFF, size

    for name in ("t64_stack_entry", "main", "t64_crash_recovery_install", "t64_exception_handler",
                 "ras_restore_duts_raw", "sc64aux_init"):
        if symbol(name)[0] >= 0x00080000:
            raise StockPreflightError(f"RAS write code symbol {name} is outside the chip-0 low-memory area")
    for name in ("__text_end", "__data_end", "__bss_end"):
        if symbol(name)[0] >= 0x00080000:
            raise StockPreflightError(f"RAS write {name} is outside the chip-0 low-memory area")
    stack = symbol("__stack")[0]
    if not 0x00080000 <= stack < 0x00200000:
        raise StockPreflightError("RAS write stack symbol is outside chip 0")
    for name, expected_size in (("g_ovh_buf", 4096), ("g_win", 256), ("g_island_canary", 256)):
        address, size = symbol(name)
        if address + expected_size > 0x00080000 or size != expected_size:
            raise StockPreflightError(f"RAS write buffer {name} is outside the chip-0 heap island")
    if symbols.get("passed") is not True:
        raise StockPreflightError("RAS write link-symbol isolation proof did not pass")

    return {
        "build_id": build_id,
        "source_commit_full": source_commit,
        "configuration": config,
        "link_isolation_passed": True,
    }


def validate_timing_ladder_build_receipt(receipt: dict, receipt_path: Path, *, rom_path: Path,
                                        rom_sha256: str, runner_sha256: str,
                                        output_path: Path) -> dict:
    """Validate a committed timing-ladder build and its chip-0 symbol manifest."""
    if receipt.get("schema") != TIMING_LADDER_BUILD_SCHEMA:
        raise StockPreflightError("timing-ladder acquisition requires its dedicated build receipt")
    if receipt.get("dirty_sources") is not False or not _is_git_commit(receipt.get("source_commit_full")):
        raise StockPreflightError("timing-ladder receipt must name a clean committed source revision")
    source_commit = receipt["source_commit_full"]
    _, ancestor_rc = git_output(["merge-base", "--is-ancestor", source_commit, "HEAD"], check=False)
    if ancestor_rc:
        raise StockPreflightError("timing-ladder source commit is not an ancestor of current HEAD")
    if (tuple(sorted(receipt.get("source_paths", []))) != tuple(sorted(TIMING_LADDER_SOURCE_PATHS)) or
            not _is_sha256(receipt.get("source_sha256"))):
        raise StockPreflightError("timing-ladder receipt source inventory is invalid")
    digest = hashlib.sha256()
    for source_name in sorted(TIMING_LADDER_SOURCE_PATHS):
        path, rel = _repo_relpath(source_name, "timing-ladder source")
        _, tracked_rc = git_output(["ls-files", "--error-unmatch", "--", rel], check=False)
        dirty, dirty_rc = git_output(["status", "--porcelain", "--untracked-files=all", "--", rel], check=False)
        if rel != source_name or tracked_rc or dirty_rc or dirty or not path.is_file():
            raise StockPreflightError(f"timing-ladder source is untracked, missing, or modified: {source_name}")
        digest.update(source_name.encode() + b"\0" + path.read_bytes() + b"\0")
    if digest.hexdigest() != receipt.get("source_sha256"):
        raise StockPreflightError("timing-ladder committed sources differ from the build receipt digest")

    def ladder_private(value: object, label: str) -> Path:
        path = Path(str(value)).expanduser().resolve()
        try:
            path.relative_to(TIMING_LADDER_PRIVATE_ROOT.resolve())
        except ValueError as exc:
            raise StockPreflightError(f"{label} must remain under {TIMING_LADDER_PRIVATE_ROOT}") from exc
        return path

    receipt_path = ladder_private(receipt_path, "timing-ladder receipt")
    rom_path = ladder_private(rom_path, "timing-ladder ROM")
    output_path = ladder_private(output_path, "timing-ladder capture output")
    recorded_rom = Path(str(receipt.get("rom", ""))).expanduser().resolve()
    if (recorded_rom != rom_path or receipt.get("rom_sha256") != rom_sha256 or
            not _is_sha256(rom_sha256) or not rom_path.is_file() or
            file_sha256(rom_path) != rom_sha256 or
            receipt.get("rom_bytes") != rom_path.stat().st_size):
        raise StockPreflightError("timing-ladder receipt does not match the ROM path, digest, and size")
    rom_bytes = rom_path.read_bytes()
    build_id = receipt.get("build_id")
    if TIMING_LADDER_ROM_MARKER not in rom_bytes or not isinstance(build_id, str) or build_id.encode() not in rom_bytes:
        raise StockPreflightError("timing-ladder ROM identity marker or build ID is missing")
    if receipt.get("physical_runner_sha256") != runner_sha256:
        raise StockPreflightError("timing-ladder receipt was not generated for this runner revision")
    if receipt.get("physical_runner_path") != "scripts/run_rdram_probe_physical.py":
        raise StockPreflightError("timing-ladder receipt names an unexpected physical runner")
    if receipt.get("evidence_class") != "HOST" or receipt.get("cleanliness") != "UNCLEAN":
        raise StockPreflightError("timing-ladder receipt must be labelled HOST and UNCLEAN")
    expected_residuals = [
        "no physical execution", "no new PHYS integrity or timing observation", "no EMU or SIM execution",
        "no throughput claim", "no independent reviewer",
    ]
    if receipt.get("residuals") != expected_residuals:
        raise StockPreflightError("timing-ladder receipt is missing its UNCLEAN residual list")
    if not _is_sha256(receipt.get("specification_sha256")):
        raise StockPreflightError("timing-ladder receipt lacks its preregistered specification digest")
    run_command_path = ladder_private(receipt.get("run_command_path"), "timing-ladder run command")
    if (not run_command_path.is_file() or not _is_sha256(receipt.get("run_command_sha256")) or
            file_sha256(run_command_path) != receipt.get("run_command_sha256")):
        raise StockPreflightError("timing-ladder exact run_command.txt is missing or differs from its receipt")
    try:
        run_command_text = run_command_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise StockPreflightError(f"cannot read timing-ladder run command: {exc}") from exc
    if run_command_text.removesuffix("\n") != receipt.get("console_command"):
        raise StockPreflightError("timing-ladder run_command.txt differs from the command in its receipt")

    config = receipt.get("configuration")
    if not isinstance(config, dict):
        raise StockPreflightError("timing-ladder receipt has no configuration")
    profile = config.get("profile")
    if profile == "pak_slow_control":
        if (config.get("boot_ras_fields") != [1, 7, 10, 4] or
                config.get("candidate_ras_fields") != [1, 8, 10, 4] or
                config.get("write_selector") != 4 or config.get("coupled_readback_selectors") != [4, 6] or
                config.get("final_selectors") != [0, 2, 4, 6] or
                config.get("positive_control_words") != 131072 or config.get("candidate_dwell_ms") != []):
            raise StockPreflightError("Pak ladder configuration is not the preregistered one-field short control")
        expected_spec = "docs/research_notes/2026-10-29_rdram_pak_slow_control_spec_v1.md"
    elif profile == "chip2_tight":
        if (config.get("boot_ras_fields") != [1, 7, 10, 4] or
                config.get("candidate_ras_fields") != [1, 1, 1, 1] or
                config.get("ras_field") != "combo" or config.get("ras_value") != 1 or
                config.get("write_selector") != 2 or config.get("coupled_readback_selectors") != [2] or
                config.get("final_selectors") != [0, 2, 4, 6] or
                config.get("candidate_dwell_ms") != []):
            raise StockPreflightError("chip-2 confirmation configuration is not the preregistered 1/1/1/1 arm")
        expected_spec = "docs/research_notes/2026-12-11_rdram_chip2_confirmation_spec_v1.md"
    elif profile == "ri_refresh":
        field = config.get("refresh_field")
        value = config.get("refresh_field_build_value")
        allowed = (field == "clean" and value in (48, 49, 50, 51)) or (field == "dirty" and value in (50, 51, 52, 53))
        if (not allowed or config.get("refresh_boot_clean") != 52 or config.get("refresh_boot_dirty") != 54 or
                config.get("refresh_dynamic_mask") != "0x00010000" or config.get("refresh_global") is not True or
                config.get("refresh_integrity_chips") != [0, 2, 4, 6] or
                config.get("refresh_dwell_ms") != [1000, 10000, 60000] or
                config.get("refresh_timing_repetitions") != 7):
            raise StockPreflightError("RI_REFRESH configuration differs from the one-field sprint rung")
        expected_spec = "docs/research_notes/2026-10-29_ri_refresh_clean_52_to_51_spec_v1.md"
    else:
        raise StockPreflightError("unknown timing-ladder profile in build receipt")
    if receipt.get("specification_path") != expected_spec:
        raise StockPreflightError("timing-ladder receipt points to the wrong preregistered specification")
    spec_path, _ = _repo_relpath(expected_spec, "timing-ladder specification")
    if not spec_path.is_file() or file_sha256(spec_path) != receipt.get("specification_sha256"):
        raise StockPreflightError("timing-ladder specification digest differs from the receipt")

    for path_key, sha_key, size_key, label in (
            ("elf_path", "elf_sha256", "elf_bytes", "timing-ladder ELF"),
            ("map_path", "map_sha256", "map_bytes", "timing-ladder link map"),
            ("symbols_path", "symbols_sha256", "symbols_bytes", "timing-ladder symbol manifest")):
        artifact = ladder_private(receipt.get(path_key), label)
        if not artifact.is_file() or file_sha256(artifact) != receipt.get(sha_key) or artifact.stat().st_size != receipt.get(size_key):
            raise StockPreflightError(f"{label} is missing or differs from its receipt")
        if path_key == "symbols_path":
            symbols = _read_json_object(artifact, label)
            if symbols.get("schema") != "t64_rdram_link_symbols_v1" or symbols.get("passed") is not True:
                raise StockPreflightError("timing-ladder link-symbol isolation proof did not pass")
            entries = symbols.get("symbols")
            if not isinstance(entries, dict):
                raise StockPreflightError("timing-ladder symbol manifest is malformed")
            for name in ("main", "t64_stack_entry", "t64_crash_recovery_install", "t64_exception_handler",
                         "t64_crash_recovery_set_pre_crash_hook", "__text_start", "__text_end",
                         "__data_end", "__bss_end"):
                row = entries.get(name)
                if not isinstance(row, dict) or not isinstance(row.get("address"), str) or int(row["address"], 16) & 0x1FFFFFFF >= 0x00080000:
                    raise StockPreflightError(f"timing-ladder code symbol {name} is outside chip 0")
            stack = int(entries["__stack"]["address"], 16) & 0x1FFFFFFF
            if not 0x00080000 <= stack < 0x00200000:
                raise StockPreflightError("timing-ladder stack is outside chip 0")
            for name, size in (("g_ovh_buf", 4096), ("g_win", 256), ("g_island_canary", 256)):
                row = entries.get(name)
                if (not isinstance(row, dict) or
                        (int(row.get("address", "-1"), 16) & 0x1FFFFFFF) + size > 0x00080000 or
                        row.get("size") != size):
                    raise StockPreflightError(f"timing-ladder live buffer {name} is outside the chip-0 island")
    return {"build_id": build_id, "source_commit_full": source_commit, "profile": profile,
            "configuration": config}


def validate_geometry_build_receipt(receipt: dict, receipt_path: Path, *, rom_path: Path,
                                    rom_sha256: str, output_path: Path) -> dict:
    """Bind a geometry probe capture to its committed sources and case matrix."""
    if receipt.get("schema") != GEOMETRY_BUILD_SCHEMA or receipt.get("dirty") is not False:
        raise StockPreflightError("geometry acquisition requires a clean geometry build receipt")
    source_commit = receipt.get("git_commit")
    if not _is_git_commit(source_commit) or not _is_ancestor(source_commit, git_output(["rev-parse", "HEAD"])[0]):
        raise StockPreflightError("geometry build commit is not an ancestor of the current repository")
    receipt_path = _require_private_path(receipt_path, "geometry build receipt")
    rom_path = _require_private_path(rom_path, "geometry ROM")
    _require_private_path(output_path, "capture output")
    if not receipt_path.is_file():
        raise StockPreflightError("geometry build receipt is missing")
    rom_record = receipt.get("rom")
    if not isinstance(rom_record, dict):
        raise StockPreflightError("geometry receipt has no ROM identity")
    recorded_rom = Path(str(rom_record.get("path", ""))).expanduser().resolve()
    if (recorded_rom != rom_path or rom_record.get("sha256") != rom_sha256 or
            not _is_sha256(rom_sha256) or not rom_path.is_file() or file_sha256(rom_path) != rom_sha256 or
            rom_record.get("bytes") != rom_path.stat().st_size or
            GEOMETRY_ROM_MARKER not in rom_path.read_bytes()):
        raise StockPreflightError("geometry receipt does not match the ROM path, hash, size and marker")
    build_id = receipt.get("build_id")
    if not isinstance(build_id, str) or not build_id or build_id.encode() not in rom_path.read_bytes():
        raise StockPreflightError("geometry build ID is absent from the ROM")
    sources = receipt.get("sources")
    if not isinstance(sources, dict) or not sources:
        raise StockPreflightError("geometry receipt has no source inventory")
    digest = hashlib.sha256()
    for name in sorted(sources):
        path, rel = _repo_relpath(name, "geometry source")
        if rel != name or not path.is_file() or not _is_sha256(sources[name]) or file_sha256(path) != sources[name]:
            raise StockPreflightError(f"geometry source differs from its receipt: {name}")
        _, tracked_rc = git_output(["ls-files", "--error-unmatch", "--", rel], check=False)
        dirty, dirty_rc = git_output(["status", "--porcelain", "--untracked-files=all", "--", rel], check=False)
        if tracked_rc or dirty_rc or dirty:
            raise StockPreflightError(f"geometry source is untracked or modified: {rel}")
        digest.update(rel.encode() + b"\0" + path.read_bytes() + b"\0")
    if digest.hexdigest() != receipt.get("source_hash_sha256"):
        raise StockPreflightError("geometry source inventory digest differs")
    case_list = receipt_path.with_name("case_list.json")
    if not case_list.is_file() or not _is_sha256(receipt.get("case_list_sha256")) or file_sha256(case_list) != receipt["case_list_sha256"]:
        raise StockPreflightError("geometry case list is missing or differs from its receipt")
    try:
        cases = json.loads(case_list.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise StockPreflightError(f"cannot read geometry case list: {exc}") from exc
    case_count = receipt.get("case_count")
    if (isinstance(case_count, bool) or not isinstance(case_count, int) or case_count < 1 or
            case_count != len(cases.get("cases", []))):
        raise StockPreflightError("geometry receipt case count does not match its nonempty case list")
    return {"build_id": build_id, "source_commit_full": source_commit, "case_list_path": str(case_list)}


def validate_rowpair_build_receipt(receipt: dict, receipt_path: Path, *, rom_path: Path,
                                   rom_sha256: str, runner_sha256: str,
                                   output_path: Path) -> dict:
    """Bind the matched row-pair run to its committed HOST-BUILD receipt and case list."""
    if receipt.get("schema") != ROWPAIR_BUILD_SCHEMA:
        raise StockPreflightError("row-pair acquisition requires the row-pair build receipt schema")
    if (receipt.get("evidence_class") != "HOST-BUILD" or
            receipt.get("physical_upload_performed") is not False or
            receipt.get("physical_measurement_performed") is not False):
        raise StockPreflightError("row-pair receipt must identify an unuploaded HOST-BUILD")

    source_commit = receipt.get("source_commit")
    if not _is_git_commit(source_commit) or not _is_ancestor(source_commit, git_output(["rev-parse", "HEAD"])[0]):
        raise StockPreflightError("row-pair build source commit is not an ancestor of the current repository")

    # The committed receipt is part of the experiment registration; the ignored
    # host-built ROM may remain in the checkout or in private build storage.
    receipt_resolved, receipt_rel = _repo_relpath(str(receipt_path), "row-pair build receipt")
    if not receipt_resolved.is_file():
        raise StockPreflightError("row-pair build receipt is missing")
    _, receipt_tracked_rc = git_output(["ls-files", "--error-unmatch", "--", receipt_rel], check=False)
    receipt_dirty, receipt_dirty_rc = git_output(
        ["status", "--porcelain", "--untracked-files=all", "--", receipt_rel], check=False)
    if receipt_tracked_rc or receipt_dirty_rc or receipt_dirty:
        raise StockPreflightError("row-pair build receipt must be committed and clean")

    output_path = _require_private_path(output_path, "row-pair capture output")
    rom_resolved = rom_path.expanduser().resolve()
    allowed_rom_roots = (ROOT.resolve(), PRIVATE_ROOT.expanduser().resolve())
    if not any(_is_relative_to(rom_resolved, allowed_root) for allowed_root in allowed_rom_roots):
        raise StockPreflightError("row-pair ROM must remain in the Tensor64 repository or Tensor64-Private")
    recorded_rom = Path(str(receipt.get("rom_path", ""))).expanduser()
    if not recorded_rom.is_absolute():
        recorded_rom = receipt_resolved.parent / recorded_rom
    recorded_rom = recorded_rom.resolve()
    try:
        rom_bytes = int(receipt.get("rom_bytes", -1))
    except (TypeError, ValueError) as exc:
        raise StockPreflightError("row-pair ROM size is invalid") from exc
    if (recorded_rom != rom_resolved or not _is_sha256(rom_sha256) or
            receipt.get("rom_sha256") != rom_sha256 or not rom_resolved.is_file() or
            file_sha256(rom_resolved) != rom_sha256 or rom_bytes != rom_resolved.stat().st_size):
        raise StockPreflightError("row-pair receipt does not match the ROM path, SHA-256, and size")
    if ROWPAIR_ROM_MARKER not in rom_resolved.read_bytes():
        raise StockPreflightError("row-pair ROM identity marker is missing")
    build_id = receipt.get("build_id")
    if not isinstance(build_id, str) or not build_id or build_id.encode() not in rom_resolved.read_bytes():
        raise StockPreflightError("row-pair build ID is absent from the ROM")

    if not _is_sha256(runner_sha256) or file_sha256(Path(__file__).resolve()) != runner_sha256:
        raise StockPreflightError("current row-pair runner SHA-256 is invalid")
    runner_rel = "scripts/run_rdram_probe_physical.py"
    runner_source_path = ROOT / runner_rel
    if not runner_source_path.is_file() or file_sha256(runner_source_path) != runner_sha256:
        raise StockPreflightError("row-pair runner checkout differs from the executed runner")
    _, runner_tracked_rc = git_output(["ls-files", "--error-unmatch", "--", runner_rel], check=False)
    runner_dirty, runner_dirty_rc = git_output(
        ["status", "--porcelain", "--untracked-files=all", "--", runner_rel], check=False)
    if runner_tracked_rc or runner_dirty_rc or runner_dirty:
        raise StockPreflightError("row-pair physical runner must be committed and clean")

    source_inventory = receipt.get("source_files_sha256")
    if (not isinstance(source_inventory, dict) or
            set(source_inventory) != set(ROWPAIR_SOURCE_FILES)):
        raise StockPreflightError("row-pair receipt has an invalid source-file inventory")
    probe_root = ROOT / "benchmarks/n64/rdram_rowpair_probe"
    for name in ROWPAIR_SOURCE_FILES:
        source_path = (probe_root / name).resolve()
        try:
            source_rel = source_path.relative_to(ROOT.resolve()).as_posix()
        except ValueError as exc:
            raise StockPreflightError(f"row-pair source escapes the Tensor64 repository: {name}") from exc
        expected_sha = source_inventory.get(name)
        if (not source_path.is_file() or not _is_sha256(expected_sha) or
                file_sha256(source_path) != expected_sha):
            raise StockPreflightError(f"row-pair source differs from its receipt: {name}")
        _, tracked_rc = git_output(["ls-files", "--error-unmatch", "--", source_rel], check=False)
        dirty, dirty_rc = git_output(
            ["status", "--porcelain", "--untracked-files=all", "--", source_rel], check=False)
        if tracked_rc or dirty_rc or dirty:
            raise StockPreflightError(f"row-pair source is untracked or modified: {source_rel}")

    case_list_path = Path(str(receipt.get("case_list_path", ""))).expanduser()
    if not case_list_path.is_absolute():
        case_list_path = Path(str(receipt.get("build_dir", ""))).expanduser() / case_list_path
    case_list_path = case_list_path.resolve()
    build_dir = Path(str(receipt.get("build_dir", ""))).expanduser().resolve()
    if not _is_relative_to(case_list_path, build_dir) or not case_list_path.is_file():
        raise StockPreflightError("row-pair case list is missing or outside its recorded build directory")
    case_list = _read_json_object(case_list_path, "row-pair case list")
    case_list_sha = hashlib.sha256(
        json.dumps(case_list, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    cases = case_list.get("cases")
    orders = case_list.get("orders")
    orders_ok = isinstance(orders, dict) and set(orders) == {str(rep) for rep in range(7)}
    if (case_list.get("schema") != "t64_rdram_rowpair_cases_v1" or
            not isinstance(cases, list) or len(cases) != 12 or case_list.get("reps") != 7 or
            case_list.get("operations") != 2048 or case_list.get("count_hz_nominal") != 46_875_000 or
            case_list.get("pair_control") != {
                "name": "cached_hot_pair", "address": "g_hot", "cache": "D-cache hot"
            } or not orders_ok or
            receipt.get("case_list_sha256") != case_list_sha):
        raise StockPreflightError("row-pair receipt does not bind the preregistered 12-case, 7-repetition list")
    return {
        "build_id": build_id,
        "source_commit_full": source_commit,
        "case_list_path": str(case_list_path),
        "case_list_sha256": case_list_sha,
        "case_count": len(cases),
    }


def validate_pak_ras_rowpair_build_receipt(receipt: dict, receipt_path: Path, *, rom_path: Path,
                                           rom_sha256: str, runner_sha256: str,
                                           output_path: Path) -> dict:
    """Bind the SCO-225 physical run to its committed host build and preregistration."""
    if receipt.get("schema") != PAK_RAS_ROWPAIR_BUILD_SCHEMA:
        raise StockPreflightError("Pak RAS row-pair acquisition requires its dedicated build receipt")
    if (receipt.get("evidence_class") != "HOST" or receipt.get("label") != "UNCLEAN" or
            receipt.get("physical_upload_performed") is not False or
            receipt.get("physical_measurement_performed") is not False or
            receipt.get("rom_rebuilt_byte_identical") is not True or
            receipt.get("rebuilt_rom_sha256") != receipt.get("rom_sha256")):
        raise StockPreflightError("Pak RAS row-pair receipt must identify an unuploaded HOST/UNCLEAN build")

    source_commit = receipt.get("source_commit")
    if not _is_git_commit(source_commit) or not _is_ancestor(source_commit, git_output(["rev-parse", "HEAD"])[0]):
        raise StockPreflightError("Pak RAS row-pair source commit is not an ancestor of the current repository")
    receipt_resolved, receipt_rel = _repo_relpath(str(receipt_path), "Pak RAS row-pair build receipt")
    if not receipt_resolved.is_file():
        raise StockPreflightError("Pak RAS row-pair build receipt is missing")
    _, receipt_tracked_rc = git_output(["ls-files", "--error-unmatch", "--", receipt_rel], check=False)
    receipt_dirty, receipt_dirty_rc = git_output(
        ["status", "--porcelain", "--untracked-files=all", "--", receipt_rel], check=False)
    if receipt_tracked_rc or receipt_dirty_rc or receipt_dirty:
        raise StockPreflightError("Pak RAS row-pair build receipt must be committed and clean")

    output_path = _require_private_path(output_path, "Pak RAS row-pair capture output")
    rom_resolved = rom_path.expanduser().resolve()
    if not any(_is_relative_to(rom_resolved, allowed) for allowed in
               (ROOT.resolve(), PRIVATE_ROOT.expanduser().resolve())):
        raise StockPreflightError("Pak RAS row-pair ROM must remain in Tensor64 or Tensor64-Private")
    recorded_rom = Path(str(receipt.get("rom_path", ""))).expanduser()
    if not recorded_rom.is_absolute():
        recorded_rom = receipt_resolved.parent / recorded_rom
    recorded_rom = recorded_rom.resolve()
    try:
        rom_bytes = int(receipt.get("rom_bytes", -1))
    except (TypeError, ValueError) as exc:
        raise StockPreflightError("Pak RAS row-pair ROM size is invalid") from exc
    if (recorded_rom != rom_resolved or not _is_sha256(rom_sha256) or
            receipt.get("rom_sha256") != rom_sha256 or not rom_resolved.is_file() or
            file_sha256(rom_resolved) != rom_sha256 or rom_bytes != rom_resolved.stat().st_size):
        raise StockPreflightError("Pak RAS row-pair receipt does not match ROM path, SHA-256, and size")
    rom_data = rom_resolved.read_bytes()
    if PAK_RAS_ROWPAIR_ROM_MARKER not in rom_data:
        raise StockPreflightError("Pak RAS row-pair ROM identity marker is missing")
    build_id = receipt.get("build_id")
    if not isinstance(build_id, str) or not build_id or build_id.encode() not in rom_data:
        raise StockPreflightError("Pak RAS row-pair build ID is absent from the ROM")

    current_runner = Path(__file__).resolve()
    if (not _is_sha256(runner_sha256) or file_sha256(current_runner) != runner_sha256 or
            receipt.get("physical_runner_sha256") != runner_sha256):
        raise StockPreflightError("Pak RAS row-pair physical runner hash differs from its receipt")
    runner_rel = "scripts/run_rdram_probe_physical.py"
    _, runner_tracked_rc = git_output(["ls-files", "--error-unmatch", "--", runner_rel], check=False)
    runner_dirty, runner_dirty_rc = git_output(
        ["status", "--porcelain", "--untracked-files=all", "--", runner_rel], check=False)
    if runner_tracked_rc or runner_dirty_rc or runner_dirty:
        raise StockPreflightError("Pak RAS row-pair physical runner must be committed and clean")

    source_inventory = receipt.get("source_files_sha256")
    if (not isinstance(source_inventory, dict) or
            set(source_inventory) != set(PAK_RAS_ROWPAIR_SOURCE_FILES)):
        raise StockPreflightError("Pak RAS row-pair receipt has an invalid source-file inventory")
    for source_rel in PAK_RAS_ROWPAIR_SOURCE_FILES:
        source_path = ROOT / source_rel
        expected_sha = source_inventory.get(source_rel)
        if not source_path.is_file() or not _is_sha256(expected_sha) or file_sha256(source_path) != expected_sha:
            raise StockPreflightError(f"Pak RAS row-pair source differs from its receipt: {source_rel}")
        _, tracked_rc = git_output(["ls-files", "--error-unmatch", "--", source_rel], check=False)
        dirty, dirty_rc = git_output(
            ["status", "--porcelain", "--untracked-files=all", "--", source_rel], check=False)
        if tracked_rc or dirty_rc or dirty:
            raise StockPreflightError(f"Pak RAS row-pair source is untracked or modified: {source_rel}")

    build_dir = Path(str(receipt.get("build_dir", ""))).expanduser().resolve()
    case_list_path = Path(str(receipt.get("case_list_path", ""))).expanduser()
    if not case_list_path.is_absolute():
        case_list_path = build_dir / case_list_path
    case_list_path = case_list_path.resolve()
    prereg_path = Path(str(receipt.get("preregistration_path", ""))).expanduser()
    if not prereg_path.is_absolute():
        prereg_path = receipt_resolved.parent / prereg_path
    prereg_path = prereg_path.resolve()
    if not _is_relative_to(case_list_path, build_dir) or not case_list_path.is_file():
        raise StockPreflightError("Pak RAS row-pair case list is missing or outside its build directory")
    case_list = _read_json_object(case_list_path, "Pak RAS row-pair case list")
    case_list_sha = hashlib.sha256(
        json.dumps(case_list, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if (case_list.get("schema") != "t64_rdram_pak_ras_rowpair_cases_v1" or
            len(case_list.get("cases", [])) != 12 or case_list.get("reps") != 7 or
            case_list.get("operations") != 2048 or receipt.get("case_list_sha256") != case_list_sha or
            file_sha256(case_list_path) != receipt.get("case_list_file_sha256")):
        raise StockPreflightError("Pak RAS row-pair case list does not match the frozen protocol")
    prereg_rel = "benchmarks/n64/rdram_pak_ras_rowpair_probe/preregistration.json"
    prereg = _read_json_object(prereg_path, "Pak RAS row-pair preregistration") if prereg_path.is_file() else {}
    prereg_hash = hashlib.sha256(
        json.dumps(prereg, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if (prereg_path != (ROOT / prereg_rel).resolve() or not prereg_path.is_file() or
            prereg_hash != receipt.get("preregistration_sha256") or
            file_sha256(prereg_path) != receipt.get("preregistration_file_sha256")):
        raise StockPreflightError("Pak RAS row-pair preregistration differs from its committed hash")
    return {
        "build_id": build_id,
        "source_commit_full": source_commit,
        "case_list_path": str(case_list_path),
        "case_list_sha256": case_list_sha,
        "case_count": 12,
        "preregistration_path": str(prereg_path),
    }


def _canonical_json_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _sha_canonical_json(value: object) -> str:
    return hashlib.sha256(_canonical_json_bytes(value)).hexdigest()


def _require_probe_commit(revision: object, label: str) -> str:
    if not _is_git_commit(revision):
        raise StockPreflightError(f"{label} is not a full Git commit")
    head, _ = git_output(["rev-parse", "HEAD"])
    if not _is_ancestor(str(revision), head):
        raise StockPreflightError(f"{label} is not an ancestor of the current repository")
    return str(revision)


def _require_probe_receipt(path: Path, expected_rel: str, label: str) -> tuple[Path, str]:
    resolved, rel = _repo_relpath(str(path), label)
    if rel != expected_rel:
        raise StockPreflightError(f"{label} must be the registered receipt at {expected_rel}")
    _committed_artifact(str(resolved), file_sha256(resolved) if resolved.is_file() else "", label,
                        git_output(["rev-parse", "HEAD"])[0])
    return resolved, rel


def _validate_probe_source_inventory(inventory: object, expected_paths: tuple[str, ...],
                                     source_commit: str, label: str) -> None:
    if not isinstance(inventory, dict) or set(inventory) != set(expected_paths):
        raise StockPreflightError(f"{label} receipt has an invalid source-file inventory")
    for rel in expected_paths:
        _committed_artifact(rel, inventory.get(rel), f"{label} source {rel}", source_commit)


def _validate_toolchain_inventory(receipt: dict, *, root_key: str,
                                  required_paths: tuple[str, ...], label: str) -> None:
    root_value = receipt.get(root_key)
    inventory = receipt.get("toolchain_sha256")
    if not isinstance(root_value, str) or not root_value:
        raise StockPreflightError(f"{label} receipt has no toolchain root")
    if not isinstance(inventory, dict) or set(inventory) != set(required_paths):
        raise StockPreflightError(f"{label} receipt has an invalid toolchain hash inventory")
    root = Path(root_value).expanduser()
    for rel in required_paths:
        candidate = root / rel
        expected = inventory.get(rel)
        if not _is_sha256(expected) or not candidate.is_file() or file_sha256(candidate) != expected:
            raise StockPreflightError(f"{label} toolchain file differs from its receipt: {rel}")


def _cpu_pipeline_case_list() -> dict:
    path = ROOT / "benchmarks/n64/cpu_pipeline_ident_probe/gen_probe.py"
    module_spec = importlib.util.spec_from_file_location("t64_cpu_pipeline_gen_probe", path)
    if module_spec is None or module_spec.loader is None:
        raise StockPreflightError("cannot load the CPU pipeline case-list generator")
    module = importlib.util.module_from_spec(module_spec)
    try:
        module_spec.loader.exec_module(module)
        value = module.build_spec()
    except Exception as exc:
        raise StockPreflightError(f"cannot regenerate the registered CPU pipeline case list: {exc}") from exc
    if not isinstance(value, dict):
        raise StockPreflightError("CPU pipeline case-list generator did not return a JSON object")
    return value


def validate_cpu_pipeline_build_receipt(receipt: dict, receipt_path: Path, *, rom_path: Path,
                                        rom_sha256: str, output_path: Path) -> dict:
    """Bind a CPU pipeline run to its committed freeze, host receipt and exact ROM."""
    label = "CPU pipeline"
    if receipt.get("schema") != CPU_PIPELINE_BUILD_SCHEMA:
        raise StockPreflightError("CPU pipeline acquisition requires the CPU pipeline build receipt schema")
    if (receipt.get("evidence") != "HOST build / UNCLEAN" or
            receipt.get("physical_upload_performed") is not False or
            receipt.get("physical_measurement_performed") is not False or
            receipt.get("emulator_run_performed") is not False):
        raise StockPreflightError("CPU pipeline receipt must identify an unexecuted HOST build")

    head, _ = git_output(["rev-parse", "HEAD"])
    source_commit = _require_probe_commit(receipt.get("source_commit"), f"{label} source commit")
    prereg_commit = _require_probe_commit(receipt.get("prereg_commit"), f"{label} preregistration commit")
    if not _is_ancestor(source_commit, prereg_commit):
        raise StockPreflightError("CPU pipeline preregistration commit does not descend from the source commit")
    _require_probe_receipt(receipt_path, "benchmarks/n64/cpu_pipeline_ident_probe/build_receipt_v1.json",
                           f"{label} build receipt")
    _validate_probe_source_inventory(receipt.get("source_sha256"), CPU_PIPELINE_SOURCE_FILES,
                                     source_commit, label)

    expected_prereg = "benchmarks/n64/cpu_pipeline_ident_probe/preregistration_v1.json"
    if receipt.get("prereg_path") != expected_prereg:
        raise StockPreflightError("CPU pipeline receipt names a noncanonical preregistration path")
    prereg_sha = receipt.get("prereg_sha256")
    prereg_path, prereg_rel, _ = _committed_artifact(
        expected_prereg, prereg_sha, f"{label} preregistration", prereg_commit
    )
    prereg_bytes = _git_file_bytes(prereg_commit, prereg_rel)
    if hashlib.sha256(prereg_bytes).hexdigest() != prereg_sha or prereg_path.read_bytes() != prereg_bytes:
        raise StockPreflightError("CPU pipeline preregistration differs from its committed freeze")
    try:
        prereg_commit_time = int(receipt.get("prereg_commit_time_unix", -1))
    except (TypeError, ValueError) as exc:
        raise StockPreflightError("CPU pipeline preregistration commit time is invalid") from exc
    committed_time, time_rc = git_output(["show", "-s", "--format=%ct", prereg_commit], check=False)
    if time_rc or not committed_time.isdigit() or int(committed_time) != prereg_commit_time:
        raise StockPreflightError("CPU pipeline preregistration commit time differs from Git")

    output_path = _require_private_path(output_path, f"{label} capture output")
    rom_resolved = rom_path.expanduser().resolve()
    allowed_roots = (ROOT.resolve(), PRIVATE_ROOT.expanduser().resolve())
    if not any(_is_relative_to(rom_resolved, root) for root in allowed_roots):
        raise StockPreflightError("CPU pipeline ROM must remain in the Tensor64 repository or Tensor64-Private")
    recorded_rom = Path(str(receipt.get("rom_path", ""))).expanduser().resolve()
    try:
        size = int(receipt.get("rom_size", -1))
    except (TypeError, ValueError) as exc:
        raise StockPreflightError("CPU pipeline ROM size is invalid") from exc
    if (recorded_rom != rom_resolved or not _is_sha256(rom_sha256) or
            receipt.get("rom_sha256") != rom_sha256 or not rom_resolved.is_file() or
            file_sha256(rom_resolved) != rom_sha256 or size != rom_resolved.stat().st_size):
        raise StockPreflightError("CPU pipeline receipt does not match the ROM path, SHA-256, and size")
    rom_bytes = rom_resolved.read_bytes()
    if CPU_PIPELINE_ROM_MARKER not in rom_bytes:
        raise StockPreflightError("CPU pipeline ROM identity marker is missing")
    build_id = receipt.get("build_id")
    if not isinstance(build_id, str) or not build_id or build_id.encode("ascii") not in rom_bytes:
        raise StockPreflightError("CPU pipeline build ID is absent from the ROM")
    for field in ("case_sha256", "build_log_sha256"):
        if not _is_sha256(receipt.get(field)):
            raise StockPreflightError(f"CPU pipeline receipt has no valid {field}")
    if receipt["case_sha256"].encode("ascii") not in rom_bytes:
        raise StockPreflightError("CPU pipeline ROM does not embed the registered case-list digest")
    spec = _cpu_pipeline_case_list()
    if _sha_canonical_json(spec) != receipt.get("case_sha256"):
        raise StockPreflightError("CPU pipeline generated case list differs from its build receipt")
    if hashlib.sha256(prereg_bytes).hexdigest() != prereg_sha:
        raise StockPreflightError("CPU pipeline preregistration bytes differ from the frozen receipt")
    prereg_data = _read_json_object(prereg_path, f"{label} preregistration")
    if (prereg_data.get("prereg_sha256") not in (None, prereg_sha) or
            prereg_data.get("case_sha256") != receipt.get("case_sha256") or
            prereg_data.get("audit", {}).get("rom_sha256") != rom_sha256):
        raise StockPreflightError("CPU pipeline preregistration does not match the receipt, cases, or ROM")
    audit = receipt.get("audit")
    if not isinstance(audit, dict) or not isinstance(audit.get("kernels"), dict) or not _is_sha256(audit.get("elf_sha256")):
        raise StockPreflightError("CPU pipeline receipt has no valid linked-kernel audit")
    if (set(audit["kernels"]) != set(spec["kernels"]) or
            not all(isinstance(row, dict) and isinstance(row.get("address"), int)
                    for row in audit["kernels"].values()) or
            not isinstance(audit.get("data_address"), int)):
        raise StockPreflightError("CPU pipeline linked-kernel audit does not match the frozen case list")
    _validate_toolchain_inventory(
        receipt, root_key="toolchain_path",
        required_paths=("bin/mips64-elf-gcc", "bin/mips64-elf-as", "bin/mips64-elf-ld",
                        "bin/n64tool", "bin/n64elfcompress", "include/n64.mk",
                        "mips64-elf/lib/libdragon.a", "mips64-elf/lib/n64.ld"),
        label=label,
    )

    return {
        "build_id": build_id,
        "source_commit_full": source_commit,
        "prereg_commit": prereg_commit,
        "prereg_sha256": prereg_sha,
        "prereg_commit_time_unix": prereg_commit_time,
        "case_list_spec": spec,
        "case_sha256": receipt["case_sha256"],
        "receipt_sha256": _sha_canonical_json(receipt),
        "head_commit": head,
    }


def validate_rsp_pairing_build_receipt(receipt: dict, receipt_path: Path, *, rom_path: Path,
                                       rom_sha256: str, output_path: Path) -> dict:
    """Bind the RSP pair run to the frozen case list, sources, toolchain and ROM."""
    label = "RSP pairing"
    if receipt.get("schema") != RSP_PAIRING_BUILD_SCHEMA:
        raise StockPreflightError("RSP pairing acquisition requires the RSP pairing build receipt schema")
    if (receipt.get("evidence_class") != "HOST" or receipt.get("label") != "UNCLEAN" or
            receipt.get("physical_execution") is not False or
            receipt.get("emulator_execution") is not False or receipt.get("gpu_training") is not False):
        raise StockPreflightError("RSP pairing receipt must identify an unexecuted HOST build")

    head, _ = git_output(["rev-parse", "HEAD"])
    source_commit = _require_probe_commit(receipt.get("source_commit"), f"{label} source commit")
    freeze_commit = _require_probe_commit(receipt.get("freeze_commit"), f"{label} freeze commit")
    _require_probe_receipt(receipt_path, "benchmarks/n64/rsp_pairing_ident_probe/build_receipt.host.json",
                           f"{label} build receipt")
    _validate_probe_source_inventory(receipt.get("source_files_sha256"), RSP_PAIRING_SOURCE_FILES,
                                     source_commit, label)
    predictions_rel = "benchmarks/n64/rsp_pairing_ident_probe/predictions.frozen.json"
    prereg_rel = "benchmarks/n64/rsp_pairing_ident_probe/preregistration.md"
    source_inventory = receipt["source_files_sha256"]
    for rel, field in ((predictions_rel, "predictions_sha256"),
                       (prereg_rel, "preregistration_sha256")):
        expected = receipt.get(field)
        frozen_bytes = _git_file_bytes(freeze_commit, rel)
        path, actual_rel, _ = _committed_artifact(rel, expected, f"{label} frozen input {rel}", head)
        if (not _is_sha256(expected) or hashlib.sha256(frozen_bytes).hexdigest() != expected or
                path.read_bytes() != frozen_bytes or source_inventory.get(rel) != expected):
            raise StockPreflightError(f"RSP pairing {field} differs from the frozen commit")

    output_path = _require_private_path(output_path, f"{label} capture output")
    rom_resolved = rom_path.expanduser().resolve()
    allowed_roots = (ROOT.resolve(), PRIVATE_ROOT.expanduser().resolve())
    if not any(_is_relative_to(rom_resolved, root) for root in allowed_roots):
        raise StockPreflightError("RSP pairing ROM must remain in the Tensor64 repository or Tensor64-Private")
    recorded_rom = Path(str(receipt.get("rom_path", ""))).expanduser().resolve()
    try:
        rom_size = int(receipt.get("rom_bytes", -1))
    except (TypeError, ValueError) as exc:
        raise StockPreflightError("RSP pairing ROM size is invalid") from exc
    if (recorded_rom != rom_resolved or not _is_sha256(rom_sha256) or
            receipt.get("rom_sha256") != rom_sha256 or not rom_resolved.is_file() or
            file_sha256(rom_resolved) != rom_sha256 or rom_size != rom_resolved.stat().st_size):
        raise StockPreflightError("RSP pairing receipt does not match the ROM path, SHA-256, and size")
    rom_bytes = rom_resolved.read_bytes()
    build_id = receipt.get("build_id")
    if (RSP_PAIRING_ROM_MARKER not in rom_bytes or not isinstance(build_id, str) or
            not build_id or build_id.encode("ascii") not in rom_bytes):
        raise StockPreflightError("RSP pairing ROM identity marker or build ID is missing")
    if receipt.get("terminal_marker") != RSP_PAIRING_TERMINAL_MARKER:
        raise StockPreflightError("RSP pairing receipt has a noncanonical terminal marker")

    case_path = Path(str(receipt.get("case_list_path", ""))).expanduser().resolve()
    expected_build_root = (ROOT / "benchmarks/n64/rsp_pairing_ident_probe/build").resolve()
    if not _is_relative_to(case_path, expected_build_root) or not case_path.is_file():
        raise StockPreflightError("RSP pairing case list is missing or outside its registered build directory")
    case_raw = case_path.read_bytes()
    case_list = _read_json_object(case_path, "RSP pairing case list")
    case_file_sha = hashlib.sha256(case_raw).hexdigest()
    if (not _is_sha256(receipt.get("case_list_sha256")) or
            _sha_canonical_json(case_list) != receipt.get("case_list_sha256") or
            case_file_sha != receipt.get("case_list_file_sha256")):
        raise StockPreflightError("RSP pairing case list differs from its canonical or file hash")
    if receipt["case_list_sha256"].encode("ascii") not in rom_bytes:
        raise StockPreflightError("RSP pairing ROM does not embed the registered case-list digest")

    build_root = expected_build_root
    for field, digest_field in (("elf_path", "elf_sha256"),
                                ("build_log_path", "build_log_sha256")):
        candidate = Path(str(receipt.get(field, ""))).expanduser().resolve()
        expected_digest = receipt.get(digest_field)
        if (not _is_relative_to(candidate, build_root) or not candidate.is_file() or
                not _is_sha256(expected_digest) or file_sha256(candidate) != expected_digest):
            raise StockPreflightError(f"RSP pairing {field} differs from its receipt")
    _validate_toolchain_inventory(
        receipt, root_key="toolchain_root",
        required_paths=("include/n64.mk", "mips64-elf/include/rsp.inc", "mips64-elf/include/rsp.h",
                        "mips64-elf/lib/libdragon.a", "mips64-elf/lib/libdragonsys.a", "mips64-elf/lib/n64.ld",
                        "bin/mips64-elf-gcc", "bin/mips64-elf-as", "bin/mips64-elf-ld",
                        "bin/mips64-elf-objcopy", "bin/n64tool", "bin/n64elfcompress", "bin/n64sym"),
        label=label,
    )

    return {
        "build_id": build_id,
        "source_commit_full": source_commit,
        "freeze_commit": freeze_commit,
        "predictions_sha256": receipt["predictions_sha256"],
        "preregistration_sha256": receipt["preregistration_sha256"],
        "case_list_path": str(case_path),
        "case_list_sha256": receipt["case_list_sha256"],
        "case_list_file_sha256": case_file_sha,
        "receipt_sha256": _sha_canonical_json(receipt),
        "receipt_file_sha256": file_sha256(receipt_path.resolve()),
        "head_commit": head,
    }


def validate_q6_build_receipt(receipt: dict, receipt_path: Path, *, rom_path: Path,
                              rom_sha256: str, output_path: Path,
                              runner_sha256: str) -> dict:
    """Bind the Q6 overlap pilot to its committed ROM, comparator and host helpers."""
    label = "Q6 integrated"
    if receipt.get("schema") != Q6_BUILD_SCHEMA:
        raise StockPreflightError("Q6 acquisition requires the Q6 integrated build receipt schema")
    if (receipt.get("domain") != "HOST" or receipt.get("data_status") != "UNCLEAN" or
            receipt.get("independent_review") is not False or
            receipt.get("calibration_eligible") is not False):
        raise StockPreflightError("Q6 receipt must identify an unreviewed HOST / UNCLEAN build")

    head, _ = git_output(["rev-parse", "HEAD"])
    source_commit = _require_probe_commit(receipt.get("source_commit"), f"{label} source commit")
    probe_root = ROOT / "benchmarks/n64/q6_integrated_probe"
    receipt_resolved, receipt_rel = _repo_relpath(str(receipt_path), f"{label} build receipt")
    if receipt_rel != "benchmarks/n64/q6_integrated_probe/build_receipt.json":
        raise StockPreflightError("Q6 build receipt must be the committed canonical receipt")
    if not receipt_resolved.is_file():
        raise StockPreflightError("Q6 build receipt is missing")
    _, tracked_rc = git_output(["ls-files", "--error-unmatch", "--", receipt_rel], check=False)
    dirty, dirty_rc = git_output(["status", "--porcelain", "--untracked-files=all", "--", receipt_rel], check=False)
    if tracked_rc or dirty_rc or dirty:
        raise StockPreflightError("Q6 build receipt must be committed and clean")

    build_spec = importlib.util.spec_from_file_location("t64_q6_build_inventory", probe_root / "build.py")
    if build_spec is None or build_spec.loader is None:
        raise StockPreflightError("cannot load Q6 build inventory")
    build_module = importlib.util.module_from_spec(build_spec)
    try:
        build_spec.loader.exec_module(build_module)
    except Exception as exc:  # noqa: BLE001
        raise StockPreflightError(f"cannot load Q6 build inventory: {exc}") from exc
    q6_sources = build_module.SOURCES
    q6_dependencies = build_module.DEPENDENCIES
    source_inventory = receipt.get("source_sha256")
    expected_sources = tuple(q6_sources + q6_dependencies)
    if not isinstance(source_inventory, dict) or set(source_inventory) != set(expected_sources):
        raise StockPreflightError("Q6 receipt has an invalid source-file inventory")
    for name in expected_sources:
        source_path = (probe_root / name).resolve()
        try:
            source_rel = source_path.relative_to(ROOT.resolve()).as_posix()
        except ValueError as exc:
            raise StockPreflightError(f"Q6 source escapes the Tensor64 repository: {name}") from exc
        _committed_artifact(source_rel, source_inventory.get(name), f"Q6 source {name}", source_commit)
    build_id = hashlib.sha256(_canonical_json_bytes(source_inventory)).hexdigest()
    if receipt.get("build_id") != build_id:
        raise StockPreflightError("Q6 build ID does not bind the committed source inventory")

    prereg_path = probe_root / "preregistration.json"
    prereg_raw = prereg_path.read_bytes()
    prereg_sha = hashlib.sha256(prereg_raw).hexdigest()
    if receipt.get("preregistration_sha256") != prereg_sha:
        raise StockPreflightError("Q6 build receipt preregistration hash differs")
    prereg_pin = (probe_root / "preregistration.sha256").read_text(encoding="ascii").split()[0]
    if prereg_pin != prereg_sha:
        raise StockPreflightError("Q6 preregistration .sha256 differs from preregistration.json")
    prereg = _read_json_object(prereg_path, "Q6 preregistration")
    expected_comparator = {
        "policy_id": "q6-known-dynamic-bits-v2",
        "masks": {
            "chip0.mode": "0x00c0c0c0",
            "chip2.mode": "0x00c0c0c0",
            "chip4.mode": "0x00c0c0c0",
            "chip6.mode": "0x00c0c0c0",
            "ri.refresh": "0x00010000",
        },
        "excluded_words": ["chip0.ref_row", "chip2.ref_row", "chip4.ref_row", "chip6.ref_row"],
        "evidence_commits": [
            "1baeb9ce23b28e901c8d3248f3e0eacc1d183170",
            "f0687449147cbffbb5e98e2122261f94ef443394",
            "db814282266b233d2be553df93524e6dc88dc3b4",
            "2ab63b0d199057a7fd2460113c510ced23453e23",
            "163a06cfa0b689b1ea89b580f5d303f9862d48f3",
            "f9e821673660c246e6c1bc4b04c5e8a4bb8430c6",
        ],
        "comparator_path": "state_comparator.py",
        "comparator_sha256": file_sha256(probe_root / "state_comparator.py"),
    }
    if prereg.get("state_comparator") != expected_comparator:
        raise StockPreflightError("Q6 preregistration does not bind the exact state comparator policy")

    helper_inventory = prereg.get("host_helpers_sha256")
    if not isinstance(helper_inventory, dict) or set(helper_inventory) != set(Q6_HELPER_FILES):
        raise StockPreflightError("Q6 preregistration has an incomplete host-helper hash inventory")
    for rel in Q6_HELPER_FILES:
        expected = helper_inventory.get(rel)
        _committed_artifact(rel, expected, f"Q6 host helper {rel}", source_commit)
    if (not _is_sha256(runner_sha256) or
            helper_inventory.get("scripts/run_rdram_probe_physical.py") != runner_sha256 or
            file_sha256(Path(__file__).resolve()) != runner_sha256):
        raise StockPreflightError("Q6 preregistration does not match the executed physical runner")

    external = prereg.get("external_helpers")
    expected_external_paths = {
        "sc64_deployer": Path(live.DEPLOYER).expanduser().resolve(),
        "park_rom": Path("/Volumes/NVM/Tensor64-Private/working/sc64_park/current.z64").resolve(),
        "park_rom_pin": Path("/Volumes/NVM/Tensor64-Private/working/sc64_park/current.sha256").resolve(),
    }
    if not isinstance(external, dict) or set(external) != set(expected_external_paths):
        raise StockPreflightError("Q6 preregistration has an incomplete external-helper inventory")
    for name, expected_path in expected_external_paths.items():
        row = external.get(name)
        if not isinstance(row, dict) or Path(str(row.get("path", ""))).expanduser().resolve() != expected_path:
            raise StockPreflightError(f"Q6 external helper path changed: {name}")
        if not _is_sha256(row.get("sha256")) or not expected_path.is_file() or file_sha256(expected_path) != row["sha256"]:
            raise StockPreflightError(f"Q6 external helper hash differs: {name}")
    if external["park_rom_pin"]["sha256"] != hashlib.sha256(expected_external_paths["park_rom_pin"].read_bytes()).hexdigest():
        raise StockPreflightError("Q6 park-ROM digest pin file differs")
    park_pin = expected_external_paths["park_rom_pin"].read_text(encoding="ascii").split()[0]
    if park_pin != external["park_rom"]["sha256"]:
        raise StockPreflightError("Q6 park-ROM pin does not name the preregistered park ROM")

    output_resolved = _require_private_path(output_path, f"{label} capture output")
    q6_output_root = (PRIVATE_ROOT / Q6_PRIVATE_SUBDIR).resolve()
    if not _is_relative_to(output_resolved, q6_output_root) or output_resolved == q6_output_root:
        raise StockPreflightError("Q6 capture output must be a new child of the recipe's private directory")
    rom_resolved = rom_path.expanduser().resolve()
    canonical_rom = (probe_root / "q6_integrated.z64").resolve()
    if (rom_resolved != canonical_rom or not _is_sha256(rom_sha256) or
            not rom_resolved.is_file() or file_sha256(rom_resolved) != rom_sha256):
        raise StockPreflightError("Q6 receipt does not match the canonical ROM path and SHA-256")
    artifact = receipt.get("artifacts", {}).get("q6_integrated.z64", {})
    if (artifact.get("sha256") != rom_sha256 or
            artifact.get("bytes") != rom_resolved.stat().st_size or
            rom_resolved.stat().st_size != 4_194_304):
        raise StockPreflightError("Q6 receipt does not pin the complete 4 MiB ROM")
    rom_bytes = rom_resolved.read_bytes()
    if Q6_ROM_MARKER not in rom_bytes or not isinstance(receipt.get("build_id"), str) or \
            receipt["build_id"].encode("ascii") not in rom_bytes:
        raise StockPreflightError("Q6 ROM marker or build ID is absent")

    artifacts = receipt.get("artifacts")
    if not isinstance(artifacts, dict) or set(artifacts) != {
            "q6_integrated.z64", "obj/q6_integrated_base.elf", "obj/q6_integrated_base.map",
            "obj/rsp_multipos_q6.elf", "obj/rsp_multipos_q6.o", "obj/weights.bin"}:
        raise StockPreflightError("Q6 receipt has an incomplete artifact hash inventory")
    for name, row in artifacts.items():
        path = probe_root / name
        if (not path.is_file() or not isinstance(row, dict) or
                not _is_sha256(row.get("sha256")) or file_sha256(path) != row["sha256"] or
                row.get("bytes") != path.stat().st_size):
            raise StockPreflightError(f"Q6 build artifact differs from its receipt: {name}")
    _committed_artifact(str(canonical_rom), rom_sha256, "Q6 ROM", head)

    return {
        "build_id": build_id,
        "source_commit_full": source_commit,
        "preregistration_sha256": prereg_sha,
        "state_comparator_sha256": expected_comparator["comparator_sha256"],
        "host_helpers_sha256": helper_inventory,
        "external_helpers": external,
        "rom_sha256": rom_sha256,
    }


def q6_decoded_reuse_bundle_dir(receipt_path: Path) -> Path:
    """Allow immutable versioned children without replacing the historical bundle."""
    root = Q6_DECODED_REUSE_BUILD_DIR.resolve()
    resolved = receipt_path.expanduser().resolve()
    parent = resolved.parent
    if resolved.name != "build_receipt.json" or not (
            parent == root or (parent.parent == root and parent.name.startswith("build-"))):
        raise StockPreflightError("Q6 decoded-reuse receipt must be in its registered root or a versioned build child")
    return parent


def validate_q6_decoded_reuse_build_receipt(receipt: dict, receipt_path: Path, *, rom_path: Path,
                                            rom_sha256: str, output_path: Path,
                                            runner_sha256: str) -> dict:
    """Validate the opt-in decoded-reuse Q6 build kept in its private build directory."""
    label = "Q6 decoded reuse"
    if (receipt.get("schema") != Q6_DECODED_REUSE_BUILD_SCHEMA or
            receipt.get("domain") != "HOST" or receipt.get("data_status") != "UNCLEAN" or
            receipt.get("independent_review") is not False or
            receipt.get("calibration_eligible") is not False):
        raise StockPreflightError("Q6 decoded-reuse receipt must identify an unreviewed HOST / UNCLEAN build")

    build_dir = q6_decoded_reuse_bundle_dir(receipt_path)
    receipt_resolved = receipt_path.expanduser().resolve()
    if not receipt_resolved.is_file():
        raise StockPreflightError("Q6 decoded-reuse build receipt is missing")

    source_commit = _require_probe_commit(receipt.get("source_commit"), f"{label} source commit")
    if receipt.get("source_commit_full") != source_commit or receipt.get("source_paths_clean") is not True:
        raise StockPreflightError("Q6 decoded-reuse source commit or cleanliness receipt is invalid")
    if not _is_sha256(receipt.get("build_id")):
        raise StockPreflightError("Q6 decoded-reuse build ID is invalid")

    build_spec = importlib.util.spec_from_file_location(
        "t64_q6_decoded_reuse_build_inventory", ROOT / "benchmarks/n64/q6_integrated_probe/build_decoded_reuse.py")
    if build_spec is None or build_spec.loader is None:
        raise StockPreflightError("cannot load Q6 decoded-reuse build inventory")
    build_module = importlib.util.module_from_spec(build_spec)
    try:
        build_spec.loader.exec_module(build_module)
    except Exception as exc:  # noqa: BLE001
        raise StockPreflightError(f"cannot load Q6 decoded-reuse build inventory: {exc}") from exc
    expected_sources = tuple(build_module.SOURCES + build_module.DEPENDENCIES)
    source_inventory = receipt.get("source_sha256")
    if not isinstance(source_inventory, dict) or set(source_inventory) != set(expected_sources):
        raise StockPreflightError("Q6 decoded-reuse receipt has an invalid source-file inventory")
    for name in expected_sources:
        _committed_artifact(name, source_inventory.get(name), f"{label} source {name}", source_commit)
    expected_build_id = hashlib.sha256(_canonical_json_bytes(source_inventory)).hexdigest()
    if receipt.get("build_id") != expected_build_id:
        raise StockPreflightError("Q6 decoded-reuse build ID does not bind the committed source inventory")

    prereg_path = build_dir / "decoded_reuse_preregistration.json"
    prereg_sha = file_sha256(prereg_path) if prereg_path.is_file() else ""
    prereg_pin_path = build_dir / "decoded_reuse_preregistration.sha256"
    if (receipt.get("preregistration_path") != str(prereg_path) or
            not _is_sha256(prereg_sha) or prereg_sha != receipt.get("preregistration_sha256") or
            not prereg_pin_path.is_file() or
            prereg_pin_path.read_text(encoding="ascii").split()[0] != prereg_sha):
        raise StockPreflightError("Q6 decoded-reuse preregistration binding is invalid")
    prereg = _read_json_object(prereg_path, "Q6 decoded-reuse preregistration")
    if prereg.get("schema") != "tensor64.q6-decoded-reuse-prereg.v1":
        raise StockPreflightError("Q6 decoded-reuse preregistration schema is invalid")
    if (prereg.get("candidate_kernel", {}).get("path") !=
            "benchmarks/n64/q6_integrated_probe/rsp_multipos_q6_reuse.S" or
            prereg.get("candidate_kernel", {}).get("active_M") != [2, 4] or
            prereg.get("candidate_kernel", {}).get("fallback_M") != [1, 8]):
        raise StockPreflightError("Q6 decoded-reuse preregistration candidate scope is invalid")
    comparator = prereg.get("state_comparator")
    comparator_path = ROOT / "benchmarks/n64/q6_integrated_probe/state_comparator.py"
    if (not isinstance(comparator, dict) or
            comparator.get("comparator_path") != "state_comparator.py" or
            comparator.get("comparator_sha256") != file_sha256(comparator_path)):
        raise StockPreflightError("Q6 decoded-reuse state comparator preregistration/hash differs")

    helper_inventory = prereg.get("host_helpers_sha256")
    if not isinstance(helper_inventory, dict) or not helper_inventory:
        raise StockPreflightError("Q6 decoded-reuse preregistration has no host-helper hashes")
    for rel, expected in helper_inventory.items():
        if source_inventory.get(rel) != expected:
            raise StockPreflightError(f"Q6 decoded-reuse helper is absent from its source inventory: {rel}")
        _committed_artifact(rel, expected, f"Q6 decoded-reuse host helper {rel}", source_commit)
    if (helper_inventory.get("scripts/run_rdram_probe_physical.py") != runner_sha256 or
            file_sha256(Path(__file__).resolve()) != runner_sha256):
        raise StockPreflightError("Q6 decoded-reuse preregistration does not match the executed physical runner")

    external = prereg.get("external_helpers")
    expected_external_paths = {
        "sc64_deployer": Path(live.DEPLOYER).expanduser().resolve(),
        "park_rom": Path("/Volumes/NVM/Tensor64-Private/working/sc64_park/current.z64").resolve(),
        "park_rom_pin": Path("/Volumes/NVM/Tensor64-Private/working/sc64_park/current.sha256").resolve(),
    }
    if not isinstance(external, dict) or set(external) != set(expected_external_paths):
        raise StockPreflightError("Q6 decoded-reuse preregistration has an incomplete external-helper inventory")
    for name, expected_path in expected_external_paths.items():
        row = external.get(name)
        if (not isinstance(row, dict) or
                Path(str(row.get("path", ""))).expanduser().resolve() != expected_path or
                not _is_sha256(row.get("sha256")) or not expected_path.is_file() or
                file_sha256(expected_path) != row["sha256"]):
            raise StockPreflightError(f"Q6 decoded-reuse external helper hash differs: {name}")
    if external["park_rom_pin"]["sha256"] != file_sha256(expected_external_paths["park_rom_pin"]):
        raise StockPreflightError("Q6 decoded-reuse park-ROM digest pin file differs")
    if expected_external_paths["park_rom_pin"].read_text(encoding="ascii").split()[0] != external["park_rom"]["sha256"]:
        raise StockPreflightError("Q6 decoded-reuse park-ROM pin does not name the preregistered park ROM")

    output_resolved = _require_private_path(output_path, f"{label} capture output")
    capture_root = (PRIVATE_ROOT / Q6_DECODED_REUSE_PRIVATE_SUBDIR).resolve()
    if not _is_relative_to(output_resolved, capture_root) or output_resolved == capture_root:
        raise StockPreflightError("Q6 decoded-reuse capture output must be a new child of its private directory")
    rom_resolved = rom_path.expanduser().resolve()
    canonical_rom = build_dir / "q6_integrated.z64"
    if (rom_resolved != canonical_rom or not _is_sha256(rom_sha256) or
            not rom_resolved.is_file() or file_sha256(rom_resolved) != rom_sha256):
        raise StockPreflightError("Q6 decoded-reuse receipt does not match its private ROM path and SHA-256")

    artifact_names = set(build_module.ARTIFACTS)
    artifacts = receipt.get("artifacts")
    if not isinstance(artifacts, dict) or set(artifacts) != artifact_names:
        raise StockPreflightError("Q6 decoded-reuse receipt has an incomplete artifact inventory")
    for name, row in artifacts.items():
        path = build_dir / name
        if (not path.is_file() or not isinstance(row, dict) or
                not _is_sha256(row.get("sha256")) or file_sha256(path) != row["sha256"] or
                row.get("bytes") != path.stat().st_size):
            raise StockPreflightError(f"Q6 decoded-reuse build artifact differs from its receipt: {name}")
    if artifacts["q6_integrated.z64"]["sha256"] != rom_sha256 or artifacts["q6_integrated.z64"]["bytes"] != 4_194_304:
        raise StockPreflightError("Q6 decoded-reuse receipt does not pin a complete 4 MiB ROM")
    rom_bytes = rom_resolved.read_bytes()
    if Q6_ROM_MARKER not in rom_bytes or expected_build_id.encode("ascii") not in rom_bytes:
        raise StockPreflightError("Q6 decoded-reuse ROM marker or build ID is absent")
    text_sizes = receipt.get("rsp_text_bytes")
    layout = prereg.get("imem_and_dmem", {})
    dmem = receipt.get("dmem", {})
    candidate = receipt.get("candidate", {})
    if (not isinstance(text_sizes, dict) or text_sizes.get("baseline") != 2184 or
            not isinstance(text_sizes.get("candidate"), int) or
            not 0 < text_sizes["candidate"] <= 4096 or
            candidate.get("candidate_rsp_text_bytes") != text_sizes["candidate"] or
            candidate.get("baseline_rsp_text_bytes") != text_sizes["baseline"] or
            layout.get("baseline_rsp_text_bytes") != text_sizes["baseline"] or
            layout.get("candidate_rsp_text_bytes") != text_sizes["candidate"] or
            layout.get("rsp_imem_capacity_bytes") != 4096 or
            dmem.get("reservation_bytes") != 4096 or
            layout.get("candidate_extra_scratch_bytes") !=
            {"M2": 32, "M4": 96, "M8_required_but_not_used": 224} or
            dmem.get("candidate_extra_scratch_bytes") !=
            {"M2": 32, "M4": 96, "M8": 224} or
            layout.get("M8_available_gap_bytes") != 64):
        raise StockPreflightError("Q6 decoded-reuse RSP IMEM/DMEM limits are invalid")

    return {
        "build_id": expected_build_id,
        "source_commit_full": source_commit,
        "preregistration_sha256": prereg_sha,
        "state_comparator_sha256": prereg.get("state_comparator", {}).get("comparator_sha256"),
        "host_helpers_sha256": helper_inventory,
        "external_helpers": external,
        "rom_sha256": rom_sha256,
        "receipt_sha256": file_sha256(receipt_resolved),
    }


def _validate_tick_case_predictions(cases: list, predictions: dict) -> None:
    names = [case.get("name") for case in cases if isinstance(case, dict)]
    if (len(names) != len(cases) or any(not isinstance(name, str) or not name for name in names) or
            len(set(names)) != len(names) or set(predictions) != set(names)):
        raise StockPreflightError("Tick prediction case set does not exactly match case_list.json")
    case_by_name = {case["name"]: case for case in cases}
    for name, row in predictions.items():
        if not isinstance(row, dict):
            raise StockPreflightError(f"Tick prediction for {name} is not an object")
        case = case_by_name[name]
        expected_metric = STOCK_CASE_METRICS.get(case.get("family"))
        if (expected_metric is None or row.get("family") != case.get("family") or
                row.get("slice") != case.get("slice") or row.get("metric") != expected_metric):
            raise StockPreflightError(f"Tick prediction for {name} has the wrong family, slice, or metric")
        bounds = [row.get("low"), row.get("median"), row.get("high")]
        if (any(not _positive_finite(value) for value in bounds) or
                not bounds[0] <= bounds[1] <= bounds[2] or
                (bounds[2] - bounds[0]) / bounds[1] > MAX_PREDICTION_RELATIVE_WIDTH):
            raise StockPreflightError(f"Tick prediction for {name} has invalid or excessively wide bounds")


def _validate_tick_heldout_medians(predictions: dict, forecast_rows: list) -> None:
    """Keep the final frozen prediction identical to its preregistered hold-out forecast."""
    for row in forecast_rows:
        if not isinstance(row, dict) or not isinstance(row.get("case_id"), str):
            raise StockPreflightError("Tick held-out forecast contains an invalid case")
        case_id = row["case_id"]
        final = predictions.get(case_id)
        if not isinstance(final, dict) or row.get("predicted") != final.get("median"):
            raise StockPreflightError(
                f"Tick final frozen median for {case_id} differs from the preregistered held-out forecast"
            )


def _verify_tick_execution_receipt(prediction: dict, case_list: dict, case_sha: str,
                                   predictions: dict, source_commit: str,
                                   prediction_commit: str) -> dict:
    ref = prediction.get("tick_execution_receipt")
    if not isinstance(ref, dict):
        raise StockPreflightError("SIM-TICK label has no source-pinned execution/freeze receipt")
    receipt_path, receipt_rel, receipt_commit = _committed_artifact(
        ref.get("path"), ref.get("sha256"), "Tick execution receipt", source_commit)
    if receipt_commit == prediction_commit or not _is_ancestor(receipt_commit, prediction_commit):
        raise StockPreflightError("Tick execution receipt must be committed before the frozen prediction")
    receipt = _read_json_object(receipt_path, "Tick execution receipt")
    if (receipt.get("schema") != "t64_rdram_tick_execution_receipt_v1" or
            receipt.get("case_list_sha256") != case_sha):
        raise StockPreflightError("Tick execution receipt schema or case-list binding is invalid")
    payload_sha = hashlib.sha256(json.dumps(predictions, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if receipt.get("prediction_payload_sha256") != payload_sha:
        raise StockPreflightError("Tick execution receipt does not bind these per-case predictions")

    simulator = receipt.get("simulator")
    execution = receipt.get("execution")
    if not isinstance(simulator, dict) or not isinstance(execution, dict):
        raise StockPreflightError("Tick execution receipt has no simulator source pin")
    revision = simulator.get("revision")
    source_files = simulator.get("source_files")
    if (not _is_git_commit(revision) or not isinstance(source_files, list) or not source_files or
            simulator.get("module") != STOCK_TICK_MODULE or
            execution.get("status") != "completed" or execution.get("module") != STOCK_TICK_MODULE or
            execution.get("source_revision") != revision or
            execution.get("prediction_payload_sha256") != payload_sha or
            not _is_sha256(execution.get("stdout_sha256")) or
            not _is_sha256(execution.get("stderr_sha256"))):
        raise StockPreflightError("Tick simulator revision/source files are missing")
    source_digest = hashlib.sha256()
    seen_sources: set[str] = set()
    for row in sorted(source_files, key=lambda item: item.get("path", "") if isinstance(item, dict) else ""):
        if not isinstance(row, dict):
            raise StockPreflightError("Tick simulator source entry must be an object")
        rel = row.get("path")
        expected = row.get("sha256")
        if (not isinstance(rel, str) or not rel or Path(rel).is_absolute() or ".." in Path(rel).parts or
                rel in seen_sources or not _is_sha256(expected)):
            raise StockPreflightError("Tick simulator source path/hash list is invalid")
        seen_sources.add(rel)
        cp = subprocess.run(["git", "show", f"{revision}:{rel}"], cwd=ROOT,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if cp.returncode or hashlib.sha256(cp.stdout).hexdigest() != expected:
            raise StockPreflightError(f"Tick simulator source differs at pinned revision: {rel}")
        source_digest.update(rel.encode() + b"\0" + cp.stdout + b"\0")
    if (STOCK_TICK_ENTRYPOINT not in seen_sources or
            simulator.get("entrypoint") != STOCK_TICK_ENTRYPOINT or
            source_digest.hexdigest() != simulator.get("source_tree_sha256")):
        raise StockPreflightError("Tick simulator entrypoint or source-tree digest is invalid")
    if not _is_ancestor(revision, source_commit):
        raise StockPreflightError("Tick simulator revision does not precede the stock build")
    plan_ref = receipt.get("validation_plan")
    plan_path, plan_rel, plan_commit = _committed_artifact(
        plan_ref.get("path") if isinstance(plan_ref, dict) else None,
        plan_ref.get("sha256") if isinstance(plan_ref, dict) else None,
        "Tick validation plan", source_commit)
    plan = _read_json_object(plan_path, "Tick validation plan")
    fit_ids, heldout_ids = plan.get("fit_case_ids"), plan.get("heldout_case_ids")
    threshold = plan.get("max_absolute_relative_error")
    case_rows = case_list.get("cases")
    expected_names = {row["name"] for row in case_rows if isinstance(row, dict) and isinstance(row.get("name"), str)}
    minimum_heldout = max(3, math.ceil(0.20 * len(expected_names)))
    if (plan.get("schema") != "t64_rdram_tick_validation_plan_v1" or
            plan.get("metric") != "max_absolute_relative_error" or
            plan.get("case_list_sha256") != case_sha or
            not isinstance(fit_ids, list) or not fit_ids or
            not isinstance(heldout_ids, list) or len(heldout_ids) < minimum_heldout or
            any(not isinstance(x, str) or not x for x in fit_ids + heldout_ids) or
            len(set(fit_ids + heldout_ids)) != len(fit_ids) + len(heldout_ids) or
            set(fit_ids + heldout_ids) != expected_names or
            not _positive_finite(threshold) or threshold > MAX_HELDOUT_MAX_RELATIVE_ERROR):
        raise StockPreflightError("Tick validation plan lacks a disjoint split or a sufficiently strict threshold")
    if not _is_ancestor(revision, plan_commit):
        raise StockPreflightError("Tick validation plan predates neither the source-pinned simulator nor its freeze")

    forecast_ref = receipt.get("heldout_forecast")
    forecast_path, forecast_rel, forecast_commit = _committed_artifact(
        forecast_ref.get("path") if isinstance(forecast_ref, dict) else None,
        forecast_ref.get("sha256") if isinstance(forecast_ref, dict) else None,
        "Tick held-out forecast", source_commit)
    forecast = _read_json_object(forecast_path, "Tick held-out forecast")
    forecast_rows = forecast.get("cases")
    if (not _is_ancestor(plan_commit, forecast_commit) or plan_commit == forecast_commit or
            forecast.get("schema") != "t64_rdram_tick_heldout_forecast_v1" or
            forecast.get("validation_plan_sha256") != plan_ref.get("sha256") or
            forecast.get("simulator_revision") != revision or not isinstance(forecast_rows, list)):
        raise StockPreflightError("Tick held-out forecast is not frozen after the plan and before observations")
    if (len(forecast_rows) != len(heldout_ids) or
            any(not isinstance(row, dict) or not isinstance(row.get("case_id"), str) or
                not _positive_finite(row.get("predicted")) for row in forecast_rows) or
            {row["case_id"] for row in forecast_rows} != set(heldout_ids)):
        raise StockPreflightError("Tick held-out forecast does not cover the predeclared hold-out cases")
    case_by_name = {row["name"]: row for row in case_rows if isinstance(row, dict)}
    for row in forecast_rows:
        case = case_by_name[row["case_id"]]
        if (row.get("family") != case.get("family") or row.get("slice") != case.get("slice") or
                row.get("metric") != STOCK_CASE_METRICS.get(case.get("family"))):
            raise StockPreflightError("Tick held-out forecast has the wrong family, slice, or metric")
    _validate_tick_heldout_medians(predictions, forecast_rows)
    heldout_forecasts = {row["case_id"]: row["predicted"] for row in forecast_rows}

    results_ref = receipt.get("heldout_results")
    results_path, results_rel, results_commit = _committed_artifact(
        results_ref.get("path") if isinstance(results_ref, dict) else None,
        results_ref.get("sha256") if isinstance(results_ref, dict) else None,
        "Tick held-out results", source_commit)
    results = _read_json_object(results_path, "Tick held-out results")
    if (not _is_ancestor(forecast_commit, results_commit) or forecast_commit == results_commit or
            results_commit == receipt_commit or not _is_ancestor(results_commit, receipt_commit)):
        raise StockPreflightError("Tick held-out results were not committed after the forecast and before the freeze")
    result_rows = results.get("cases")
    if (results.get("schema") != "t64_rdram_tick_heldout_results_v1" or
            results.get("validation_plan_sha256") != plan_ref.get("sha256") or
            results.get("simulator_revision") != revision or not isinstance(result_rows, list)):
        raise StockPreflightError("Tick held-out results are not bound to the plan and simulator revision")
    if (len(result_rows) != len(heldout_ids) or
            any(not isinstance(row, dict) or not isinstance(row.get("case_id"), str) for row in result_rows) or
            {row["case_id"] for row in result_rows} != set(heldout_ids)):
        raise StockPreflightError("Tick held-out results do not cover the predeclared hold-out cases")
    errors = []
    for row in result_rows:
        if (not isinstance(row, dict) or not _positive_finite(row.get("predicted")) or
                not _positive_finite(row.get("observed")) or
                row.get("predicted") != heldout_forecasts.get(row.get("case_id"))):
            raise StockPreflightError("Tick held-out result has an invalid predicted/observed value")
        error = abs(row["predicted"] - row["observed"]) / row["observed"]
        if (isinstance(row.get("absolute_relative_error"), bool) or
                not isinstance(row.get("absolute_relative_error"), (int, float)) or
                not math.isclose(row["absolute_relative_error"], error, rel_tol=1e-6, abs_tol=1e-9)):
            raise StockPreflightError("Tick held-out relative error does not recompute")
        errors.append(error)
    max_error = max(errors)
    if (results.get("max_absolute_relative_error") != max_error or
            results.get("threshold") != threshold or max_error > threshold or
            results.get("status") != "PASS"):
        raise StockPreflightError("Tick held-out results fail the predeclared maximum-error threshold")
    heldout_sources = results.get("sources")
    if not isinstance(heldout_sources, list) or not heldout_sources:
        raise StockPreflightError("Tick held-out results have no measured evidence sources")
    heldout_source_cases: set[str] = set()
    heldout_source_refs = []
    for item in heldout_sources:
        if (not isinstance(item, dict) or item.get("evidence_class") != "MEASURED-PHYS" or
                item.get("role") != "heldout" or not isinstance(item.get("id"), str) or not item["id"]):
            raise StockPreflightError("Tick held-out evidence needs a MEASURED-PHYS held-out source ID")
        cases_used = item.get("case_ids")
        if not isinstance(cases_used, list) or not cases_used or any(not isinstance(x, str) for x in cases_used):
            raise StockPreflightError("Tick held-out evidence omits its case IDs")
        heldout_source_cases.update(cases_used)
        rel, evidence_sha = _evidence_file(item, "held-out")
        heldout_source_refs.append({"id": item["id"], "path": rel, "sha256": evidence_sha})
    if heldout_source_cases != set(heldout_ids):
        raise StockPreflightError("Tick held-out evidence does not exactly cover the hold-out split")

    calibration = receipt.get("calibration_sources")
    if not isinstance(calibration, list) or not calibration:
        raise StockPreflightError("Tick receipt has no calibration source IDs/digests")
    calibration_ids: set[str] = set()
    fit_source_cases: set[str] = set()
    calibration_source_refs = []
    for item in calibration:
        if (not isinstance(item, dict) or not isinstance(item.get("id"), str) or not item["id"] or
                item.get("role") != "fit" or item.get("evidence_class") != "MEASURED-PHYS"):
            raise StockPreflightError("Tick calibration source needs a unique MEASURED-PHYS fit ID")
        if item["id"] in calibration_ids:
            raise StockPreflightError("Tick calibration source IDs are duplicated")
        calibration_ids.add(item["id"])
        cases_used = item.get("case_ids")
        if not isinstance(cases_used, list) or not cases_used or any(not isinstance(x, str) for x in cases_used):
            raise StockPreflightError("Tick calibration source omits its fit case IDs")
        fit_source_cases.update(cases_used)
        rel, evidence_sha = _evidence_file(item, "calibration")
        calibration_source_refs.append({"id": item["id"], "path": rel, "sha256": evidence_sha})
    if (fit_source_cases != set(fit_ids) or set(heldout_ids) & fit_source_cases or
            calibration_ids & {item["id"] for item in heldout_sources}):
        raise StockPreflightError("Tick calibration inputs leak held-out cases or omit predeclared fit cases")

    feature_domain = receipt.get("feature_domain")
    expected_names = {case["name"] for case in case_list["cases"]}
    if not isinstance(feature_domain, dict):
        raise StockPreflightError("Tick receipt has no feature-domain/extrapolation declaration")
    supported = feature_domain.get("supported_case_names")
    extrapolated = feature_domain.get("extrapolated_case_names")
    unsupported = feature_domain.get("unsupported_case_names")
    domain = feature_domain.get("hardware_domain")
    if (not isinstance(supported, list) or not isinstance(extrapolated, list) or
            not isinstance(unsupported, list) or not isinstance(domain, dict) or
            any(not isinstance(name, str) for names in (supported, extrapolated, unsupported) for name in names) or
            set(supported) & set(extrapolated) or set(supported) & set(unsupported) or
            set(extrapolated) & set(unsupported) or set(supported) | set(extrapolated) | set(unsupported) != expected_names or
            unsupported or domain.get("memory_bytes") != 8 * 1024 * 1024 or
            domain.get("expansion_pak") is not True or domain.get("vi") != "off" or
            domain.get("ri_timing") != "boot_read_only"):
        raise StockPreflightError("Tick feature-domain declaration is incomplete or includes unsupported cases")
    _validate_tick_case_predictions(case_list["cases"], predictions)
    return {
        "prediction_commit": prediction_commit,
        "execution_receipt_path": receipt_rel,
        "execution_receipt_sha256": ref["sha256"],
        "simulator_revision": revision,
        "validation_plan_path": plan_rel,
        "heldout_forecast_path": forecast_rel,
        "heldout_results_path": results_rel,
        "heldout_max_absolute_relative_error": max_error,
        "heldout_threshold": threshold,
        "calibration_sources": calibration_source_refs,
        "heldout_sources": heldout_source_refs,
        "feature_domain": feature_domain,
        "case_list_sha256": case_sha,
    }


def validate_stock_tick_preregistration(receipt: dict, receipt_path: Path) -> dict:
    """Validate a frozen Tick result against the exact build and committed source tree."""
    prediction_name = receipt.get("prediction_path")
    prediction_sha = receipt.get("prediction_sha256")
    if not isinstance(prediction_name, str) or not prediction_name:
        raise StockPreflightError("build receipt is missing prediction_path")
    if not _is_sha256(prediction_sha):
        raise StockPreflightError("build receipt is missing a valid prediction_sha256")

    prediction_path = Path(prediction_name).expanduser().resolve()
    try:
        prediction_rel = prediction_path.relative_to(ROOT).as_posix()
    except ValueError as exc:
        raise StockPreflightError("Tick prediction must be a tracked file inside the Tensor64 repository") from exc
    if not prediction_path.is_file():
        raise StockPreflightError(f"Tick prediction file is missing: {prediction_rel}")
    if file_sha256(prediction_path) != prediction_sha:
        raise StockPreflightError("Tick prediction SHA-256 does not match the build receipt")

    _, tracked_rc = git_output(["ls-files", "--error-unmatch", "--", prediction_rel], check=False)
    if tracked_rc:
        raise StockPreflightError("Tick prediction is not committed (path is not tracked)")
    dirty, dirty_rc = git_output(["status", "--porcelain", "--untracked-files=all", "--", prediction_rel], check=False)
    if dirty_rc:
        raise StockPreflightError("cannot verify Tick prediction working-tree state")
    if dirty:
        raise StockPreflightError("Tick prediction has uncommitted changes")

    prediction_commit, commit_rc = git_output(["log", "-1", "--format=%H", "--", prediction_rel], check=False)
    if commit_rc or not _is_git_commit(prediction_commit):
        raise StockPreflightError("cannot identify a committed Tick prediction revision")
    source_commit = receipt.get("source_commit_full")
    if not _is_git_commit(source_commit):
        raise StockPreflightError("build receipt has no valid full source commit")
    _, pred_ancestor_rc = git_output(["merge-base", "--is-ancestor", prediction_commit, source_commit], check=False)
    if pred_ancestor_rc:
        raise StockPreflightError("Tick prediction commit does not precede the build source commit")
    _, source_ancestor_rc = git_output(["merge-base", "--is-ancestor", source_commit, "HEAD"], check=False)
    if source_ancestor_rc:
        raise StockPreflightError("build source commit is not an ancestor of the current repository commit")

    case_list_path = receipt_path.resolve().parent / "case_list.json"
    if not case_list_path.is_file():
        raise StockPreflightError("build case_list.json is missing; cannot bind Tick results to ROM cases")
    try:
        case_list = json.loads(case_list_path.read_text(encoding="utf-8"))
        prediction = json.loads(prediction_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise StockPreflightError(f"Tick prediction or case list is unreadable: {exc}") from exc
    if not isinstance(case_list, dict):
        raise StockPreflightError("build case_list.json must be a JSON object")
    if not isinstance(prediction, dict):
        raise StockPreflightError("Tick prediction must be a JSON object")
    canonical_cases = json.dumps(case_list, sort_keys=True, separators=(",", ":")).encode()
    case_list_sha = hashlib.sha256(canonical_cases).hexdigest()
    if receipt.get("case_list_sha256") != case_list_sha:
        raise StockPreflightError("case_list.json does not match the build receipt")
    cases = case_list.get("cases") if isinstance(case_list, dict) else None
    if (case_list.get("schema") != "t64_rdram_stock_cases_v1" or not isinstance(cases, list) or
            len(cases) != receipt.get("case_count") or not cases):
        raise StockPreflightError("build receipt does not describe a complete stock-probe case list")

    sim_tick = prediction.get("sim_tick")
    if (prediction.get("schema") != "t64_frozen_predictions_v1" or
            prediction.get("probe") != "rdram_stock_timing_probe_v1" or
            prediction.get("prediction_class") != STOCK_TICK_CLASS or
            not isinstance(sim_tick, dict) or sim_tick.get("status") != STOCK_TICK_STATUS):
        status = sim_tick.get("status", "missing") if isinstance(sim_tick, dict) else "missing"
        raise StockPreflightError(
            f"Tick prediction is not a frozen {STOCK_TICK_CLASS} result (sim_tick.status={status})"
        )
    if prediction.get("case_list_sha256") != case_list_sha:
        raise StockPreflightError("Tick prediction is not bound to this ROM case list")

    predictions = prediction.get("case_predictions")
    if not isinstance(predictions, dict):
        raise StockPreflightError("Tick prediction has no per-case case_predictions")
    names = [case.get("name") for case in cases if isinstance(case, dict)]
    if (len(names) != len(cases) or any(not isinstance(name, str) or not name for name in names) or
            len(set(names)) != len(names) or set(predictions) != set(names)):
        raise StockPreflightError("Tick prediction case set does not exactly match case_list.json")
    execution = _verify_tick_execution_receipt(
        prediction, case_list, case_list_sha, predictions, source_commit, prediction_commit
    )
    return {
        "prediction_path": str(prediction_path),
        "prediction_sha256": prediction_sha,
        "prediction_class": prediction["prediction_class"],
        "sim_tick_status": sim_tick["status"],
        "case_list_sha256": case_list_sha,
        **execution,
    }


def zhash(path: Path) -> str:
    cp = subprocess.run(["zhash", str(path)], check=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return cp.stdout.split()[0]


def stamps() -> dict:
    now = dt.datetime.now(dt.timezone.utc)
    return {"utc": now.isoformat(), "pdt": now.astimezone(PT).isoformat()}


def utc_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def probe_helper_hashes(kind: str) -> dict[str, str]:
    """Pin the runner, lock/USB helpers, offline verifier and deployer used by a Tick run."""
    verifier = ("benchmarks/n64/cpu_pipeline_ident_probe/verify_capture.py"
                if kind == "cpu_pipeline" else
                "benchmarks/n64/rsp_pairing_ident_probe/verify_capture.py")
    paths = ["scripts/run_rdram_probe_physical.py", "scripts/sc64_live.py",
             "scripts/sc64_lock.py", "scripts/sc64_aux_control.py", verifier]
    if kind == "cpu_pipeline":
        paths.append("benchmarks/n64/cpu_pipeline_ident_probe/gen_probe.py")
    head, _ = git_output(["rev-parse", "HEAD"])
    hashes: dict[str, str] = {}
    for rel in paths:
        path, _, _ = _committed_artifact(rel, file_sha256(ROOT / rel), f"runner helper {rel}", head)
        hashes[rel] = file_sha256(path)
    deployer = Path(live.DEPLOYER).expanduser().resolve()
    if not deployer.is_file():
        raise StockPreflightError(f"SC64 deployer executable is missing: {deployer}")
    hashes["sc64_deployer_executable"] = file_sha256(deployer)
    return hashes


def deployer_version() -> str:
    try:
        cp = subprocess.run([str(live.DEPLOYER), "--version"], text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, timeout=10)
        return cp.stdout.strip() or f"rc={cp.returncode}"
    except Exception as exc:  # noqa: BLE001
        return f"unavailable: {exc}"


def repo_commit() -> str:
    cp = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True,
                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if cp.returncode:
        raise RuntimeError(f"cannot pin repository commit: {cp.stdout.strip()}")
    return cp.stdout.strip()


def reader(proc: subprocess.Popen, q: "queue.Queue[bytes | None]") -> None:
    stream = proc.stdout
    if stream is None:
        q.put(None)
        return
    while True:
        chunk = stream.read(65536)
        if not chunk:
            break
        q.put(chunk)
    q.put(None)


def drain_terminal_suffix(q: "queue.Queue[bytes | None]", consume, *, aux_idle_seen: bool,
                          wait_for_aux_idle: bool, timeout_seconds: float = RAS_TERMINAL_SUFFIX_TIMEOUT_SECONDS) -> bool:
    """Wait for the guest's explicit idle marker, then preserve bytes already queued by the reader."""
    if wait_for_aux_idle and not aux_idle_seen:
        deadline = time.monotonic() + max(0.0, timeout_seconds)
        while not aux_idle_seen:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                chunk = q.get(timeout=remaining)
            except queue.Empty:
                break
            if chunk is None:
                break
            aux_idle_seen = bool(consume(chunk)) or aux_idle_seen

    # The reader is asynchronous; drain everything it has already received without adding
    # another quiet-period wait after the guest has declared itself idle.
    while True:
        try:
            chunk = q.get_nowait()
        except queue.Empty:
            break
        if chunk is None:
            break
        aux_idle_seen = bool(consume(chunk)) or aux_idle_seen
    return aux_idle_seen


class RawCapture:
    """Exclusive marker-bound byte capture, created before the USB listener."""

    def __init__(self, path: Path, session_id: str):
        if not RUNNER_SESSION_ID_RE.fullmatch(session_id):
            raise ValueError("runner session id must be a lowercase UUIDv4")
        self.path = path
        self.session_id = session_id
        self.marker = RUNNER_SESSION_HEADER_PREFIX + session_id.encode("ascii") + b"\n"
        self.stream = path.open("xb")
        self.capture_hash = hashlib.sha256()
        self.payload_hash = hashlib.sha256()
        self.capture_size = 0
        self.payload_size = 0
        self.closed = False
        self._write(self.marker, payload=False)
        self.stream.flush()
        os.fsync(self.stream.fileno())

    def _write(self, data: bytes, *, payload: bool) -> None:
        self.stream.write(data)
        self.capture_hash.update(data)
        self.capture_size += len(data)
        if payload:
            self.payload_hash.update(data)
            self.payload_size += len(data)

    def write(self, data: bytes) -> None:
        if self.closed:
            raise ValueError("raw capture is already closed")
        self._write(data, payload=True)

    def close(self) -> None:
        if self.closed:
            return
        self.stream.flush()
        os.fsync(self.stream.fileno())
        self.stream.close()
        self.closed = True

    def receipt_fields(self) -> dict:
        return {
            "runner_session_id": self.session_id,
            "raw_capture_path": self.path.name,
            "capture_sha256": self.capture_hash.hexdigest(),
            "capture_size_bytes": self.capture_size,
            "capture_payload_sha256": self.payload_hash.hexdigest(),
            "capture_payload_size_bytes": self.payload_size,
        }


class _Tee:
    """Mirror SC64 session diagnostics to stderr and a host evidence buffer."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, value: str) -> int:
        for stream in self.streams:
            stream.write(value)
        return len(value)

    def flush(self) -> None:
        for stream in self.streams:
            stream.flush()


@contextlib.contextmanager
def _recorded_rowpair_session(action: str, *, wait_timeout: float, hold_timeout: float,
                              output_path: Path, meta: dict,
                              park_readback_path: Path | None = None):
    """Run the normal lock context and preserve its park/fallback teardown evidence."""
    diagnostic = io.StringIO()
    tee = _Tee(sys.stderr, diagnostic)
    try:
        with contextlib.redirect_stderr(tee):
            with sc64_session(action, wait_timeout=wait_timeout, hold_timeout=hold_timeout,
                              preflight_ping=True, teardown_reboot=True,
                              park_readback_path=park_readback_path) as session:
                yield session
    finally:
        if output_path.is_dir():
            log_path = output_path / "session_stderr.log"
            log_path.write_text(diagnostic.getvalue(), encoding="utf-8")
            transcript = diagnostic.getvalue()
            park_match = re.search(r"Teardown: parked console on ([0-9a-fA-F]{8})", transcript)
            readback_match = re.search(r"Teardown: park readback matched ([0-9a-fA-F]{8})", transcript)
            fallback = "Teardown: fallback AUX reboot" in transcript
            if readback_match:
                teardown = {"mode": "park_rom_readback_verified",
                            "park_rom_sha256_prefix": readback_match.group(1).lower()}
            elif park_match:
                teardown = {"mode": "park_rom_uploaded", "park_rom_sha256_prefix": park_match.group(1).lower()}
            elif fallback:
                teardown = {"mode": "aux_reboot_fallback"}
            else:
                teardown = {"mode": "result_not_reported_by_session"}
            teardown["evidence_log"] = log_path.name
            meta["teardown"] = teardown
            meta["teardown_evidence_lines"] = [
                line for line in transcript.splitlines() if "Teardown:" in line
            ]
            meta_path = output_path / "run_meta.json"
            if meta_path.exists():
                tmp_path = output_path / "run_meta.json.tmp"
                tmp_path.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                tmp_path.replace(meta_path)


def timestamp_usb_bytes(display, pending: bytearray, data: bytes = b"", *, flush_tail: bool = False) -> list[str]:
    """Render raw USB bytes as timestamped UTF-8 lines without changing their raw artifact."""
    pending.extend(data)
    lines: list[bytes] = []
    while True:
        newline = pending.find(b"\n")
        if newline < 0:
            break
        lines.append(bytes(pending[:newline + 1]))
        del pending[:newline + 1]
    if flush_tail and pending:
        lines.append(bytes(pending))
        pending.clear()
    decoded: list[str] = []
    for raw_line in lines:
        line = raw_line.decode("utf-8", errors="replace")
        stamp = dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds")
        display.write(f"{stamp} {line}")
        display.flush()
        sys.stdout.write(line)
        decoded.append(line)
    return decoded


def validate_runner_capture_binding(path: Path, run_meta: dict) -> dict:
    """Verify the pre-listener UUID marker and byte/sha binding for a raw artifact."""
    errors: list[str] = []
    session_id = run_meta.get("runner_session_id")
    if not isinstance(session_id, str) or not RUNNER_SESSION_ID_RE.fullmatch(session_id):
        errors.append("run metadata has no valid lowercase UUIDv4 runner_session_id")
        return {"passed": False, "errors": errors}
    try:
        raw = path.read_bytes()
    except OSError as exc:
        return {"passed": False, "errors": [f"cannot read raw capture: {exc}"]}
    expected = RUNNER_SESSION_HEADER_PREFIX + session_id.encode("ascii")
    header, separator, payload = raw.partition(b"\n")
    if not separator or header != expected:
        errors.append("raw capture UUID marker does not match run metadata")
    if raw.count(RUNNER_SESSION_HEADER_PREFIX) != 1:
        errors.append("raw capture does not contain exactly one runner UUID marker")
    if run_meta.get("raw_capture_path") != path.name:
        errors.append("raw capture filename differs from run metadata")
    if run_meta.get("runner_session_marker_flushed") is not True:
        errors.append("run metadata does not confirm the UUID marker was flushed before listening")
    if run_meta.get("capture_size_bytes") != len(raw):
        errors.append("raw capture byte size differs from run metadata")
    if run_meta.get("capture_sha256") != hashlib.sha256(raw).hexdigest():
        errors.append("raw capture SHA-256 differs from run metadata")
    if run_meta.get("capture_payload_size_bytes") != len(payload):
        errors.append("raw capture payload byte size differs from run metadata")
    if run_meta.get("capture_payload_sha256") != hashlib.sha256(payload).hexdigest():
        errors.append("raw capture payload SHA-256 differs from run metadata")
    return {
        "passed": not errors,
        "errors": errors,
        "session_id": session_id,
        "capture_sha256": hashlib.sha256(raw).hexdigest(),
        "capture_size_bytes": len(raw),
        "payload_sha256": hashlib.sha256(payload).hexdigest(),
        "payload_size_bytes": len(payload),
    }


def crc32_update(crc: int, data: bytes) -> int:
    crc ^= 0xFFFFFFFF
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = (crc >> 1) ^ (0xEDB88320 if crc & 1 else 0)
    return crc ^ 0xFFFFFFFF


def ras_fields(line: str) -> tuple[str, dict[str, str]]:
    parts = line.rstrip("\r\n").split(",")
    tag = parts[1] if len(parts) > 1 else ""
    fields: dict[str, str] = {}
    for item in parts[2:]:
        if "=" in item:
            key, value = item.split("=", 1)
            fields[key] = value
    return tag, fields


def verify_ras_write_capture(path: Path, expected_build_id: str | None = None) -> dict:
    errors: list[str] = []
    crc = 0
    count = 0
    records: dict[str, list[dict[str, str]]] = {}
    done: dict[str, str] | None = None
    start: dict[str, str] | None = None
    tries: list[dict[str, str]] = []
    aux_idle = 0
    error_records = 0
    for raw in path.read_text(encoding="utf-8").splitlines(keepends=True):
        _, body = raw.split(" ", 1) if " " in raw else ("", raw)
        if not body.startswith("T64RAS,"):
            continue
        tag, fields = ras_fields(body)
        if tag == "DONE":
            if done is not None:
                errors.append("multiple DONE records")
            done = fields
            continue
        if tag == "START":
            if start is not None:
                errors.append("multiple START records")
            start = fields
            continue
        if tag == "TRY":
            tries.append(fields)
            continue
        if tag == "ERROR":
            error_records += 1
            continue
        if tag == "AUX_IDLE":
            aux_idle += 1
            continue
        crc = crc32_update(crc, (body.rstrip("\r\n") + "\n").encode("utf-8"))
        count += 1
        records.setdefault(tag, []).append(fields)

    if start is None:
        errors.append("missing RAS write ROM START identity")
    if error_records:
        errors.append(f"capture contains {error_records} guest ERROR records")
    if aux_idle != 1:
        errors.append(f"expected one AUX_IDLE record, found {aux_idle}")
    if done is None:
        errors.append("missing DONE record")
    else:
        if done.get("status") != "passed":
            errors.append(f"DONE status is {done.get('status', 'missing')}")
        if done.get("lines") != str(count):
            errors.append(f"DONE line count {done.get('lines', 'missing')} != {count}")
        if done.get("crc32", "").lower() != f"{crc:08x}":
            errors.append(f"DONE CRC {done.get('crc32', 'missing')} != {crc:08x}")

    def one(tag: str) -> dict[str, str]:
        rows = records.get(tag, [])
        if len(rows) != 1:
            errors.append(f"expected one {tag} record, found {len(rows)}")
            return rows[0] if rows else {}
        return rows[0]

    meta = one("META")
    addr = one("ADDR")
    baseline = one("BASELINE")
    profile = meta.get("schema")
    is_v2 = profile == "t64_rdram_ras_write_v2"
    is_v3 = profile == "t64_rdram_ras_write_v3"
    new_retention_policy = is_v3 and meta.get("retention_policy") == "new_candidate_only"
    if (profile not in ("t64_rdram_ras_write_v1", "t64_rdram_ras_write_v2", "t64_rdram_ras_write_v3") or
            meta.get("pak") != "1"):
        errors.append("capture does not identify the one-field Pak RAS write profile")
    expected_rom = ("t64_rdram_ras_probe_v6" if is_v3 else
                    "t64_rdram_ras_probe_v5" if is_v2 else "t64_rdram_ras_probe_v4")
    if start is not None and start.get("rom") != expected_rom:
        errors.append("missing or incorrect RAS write ROM START identity")
    if meta.get("memory_size") != str(8 * 1024 * 1024):
        errors.append("expected 8 MiB RDRAM")
    if is_v3:
        if (meta.get("candidate") != "pak_explicit_restore_4_to_2" or
                meta.get("boot_fields") != "1/7/10/4" or
                meta.get("stage_sense_fields") != "1/2/10/4" or
                meta.get("stage_irest_fields") != "1/2/2/4" or
                meta.get("candidate_fields") != "1/2/2/2" or
                meta.get("boot_ras") != "040a1c10" or
                meta.get("stage_sense_ras") != "040a0810" or
                meta.get("stage_irest_ras") != "04080810" or
                meta.get("candidate_ras") != "08080810"):
            errors.append("META does not bind both passing Pak stages and the one-field explicit-restore 4-to-2 change")
    elif is_v2:
        if (meta.get("candidate") != "pak_implicit_restore_10_to_2" or
                meta.get("boot_fields") != "1/7/10/4" or meta.get("stage_fields") != "1/2/10/4" or
                meta.get("candidate_fields") != "1/2/2/4" or meta.get("boot_ras") != "040a1c10" or
                meta.get("stage_ras") != "040a0810" or meta.get("candidate_ras") != "04080810"):
            errors.append("META does not bind the staged sense-2 and one-field implicit-restore 10-to-2 change")
    elif (meta.get("candidate") != "pak_sense_7_to_2" or meta.get("boot_ras") != "040a1c10" or
          meta.get("candidate_ras") != "040a0810"):
        errors.append("META does not bind the requested Pak sense-only 7-to-2 change")
    if expected_build_id is not None and meta.get("build_id") != expected_build_id:
        errors.append("runtime build ID does not match the committed build receipt")
    if new_retention_policy and meta.get("candidate_dwell_ms") != "1000/10000/60000":
        errors.append("META does not bind the candidate's full retention dwell")

    low_addresses = ("heap_end", "text_end", "data_end", "bss_end")
    for key in low_addresses:
        try:
            if int(addr[key], 16) >= 0x00080000:
                errors.append(f"ADDR.{key} is outside the chip-0 low-memory area")
        except (KeyError, ValueError):
            errors.append(f"missing or invalid ADDR.{key}")
    for key, size in (("ovh_buf", 4096), ("win", 256), ("canary", 256)):
        try:
            if int(addr[key], 16) + size > 0x00080000:
                errors.append(f"ADDR.{key} range is outside the chip-0 heap island")
        except (KeyError, ValueError):
            errors.append(f"missing or invalid ADDR.{key}")
    try:
        heap_top = int(addr["heap_top"], 16)
        stack = int(addr["stack"], 16)
        stack_base = int(addr["stack_base"], 16)
        if heap_top != 0x00080000:
            errors.append(f"heap_top {heap_top:08x} != 00080000")
        if not 0 <= int(addr["heap_end"], 16) < heap_top:
            errors.append("heap_end is not below the capped heap top")
        if not 0x00080000 <= stack < 0x00200000 or not 0x00080000 <= stack_base < 0x00200000:
            errors.append("runtime stack is outside chip 0")
    except (KeyError, ValueError):
        errors.append("missing or invalid heap_top/stack ADDR fields")
    if addr.get("buffers_ok") != "1" or addr.get("layout_ok") != "1":
        errors.append("runtime address-isolation preflight did not pass")
    if baseline.get("read_only") != "0" or baseline.get("restored") != "1" or baseline.get("expected") != "040a1c10":
        errors.append("boot-timing startup restore/readback did not pass")

    expected_chips = {"0", "2", "4", "6"}
    before = records.get("REG_BEFORE", [])
    after = records.get("REG", [])
    if {row.get("chip") for row in before} != expected_chips or len(before) != 4:
        errors.append("raw startup register capture does not contain selectors 0, 2, 4, and 6 exactly once")
    if {row.get("chip") for row in after} != expected_chips or len(after) != 4:
        errors.append("boot-timing restore readback does not contain selectors 0, 2, 4, and 6 exactly once")
    for row in before:
        if row.get("chip") == "0" and row.get("ras") != "040a1c10":
            errors.append("recovery selector 0 was not at the IPL3 boot timing")
    for row in after:
        if row.get("ras") != "040a1c10" or row.get("expected") != "040a1c10" or row.get("match") != "1":
            errors.append(f"selector {row.get('chip', '?')} was not restored to boot timing")

    if is_v3:
        expected_results = [
            ("CONTROL_ONBOARD", "2", "1/7/10/4", 0, 1),
            ("CONTROL_PAK", "4", "1/7/10/4", 0, 1),
            ("CONTROL_PAK", "6", "1/7/10/4", 0, 1),
            ("STAGE_PAK_SENSE2", "4", "1/2/10/4", 1, 1),
            ("STAGE_PAK_SENSE2", "6", "1/2/10/4", 0, 1),
            ("STAGE_PAK_IREST2", "4", "1/2/2/4", 1, 1),
            ("STAGE_PAK_IREST2", "6", "1/2/2/4", 0, 1),
            ("PAK_EREST2", "4", "1/2/2/2", 1, 1),
            ("PAK_EREST2", "6", "1/2/2/2", 0, 1),
            ("BASE_END_PAK", "4", "1/7/10/4", 0, 0),
            ("BASE_END_PAK", "6", "1/7/10/4", 0, 0),
        ]
    elif is_v2:
        expected_results = [
            ("CONTROL_ONBOARD", "2", "1/7/10/4", 0, 1),
            ("CONTROL_PAK", "4", "1/7/10/4", 0, 1),
            ("CONTROL_PAK", "6", "1/7/10/4", 0, 1),
            ("STAGE_PAK_SENSE2", "4", "1/2/10/4", 1, 1),
            ("STAGE_PAK_SENSE2", "6", "1/2/10/4", 0, 1),
            ("PAK_IREST2", "4", "1/2/2/4", 1, 1),
            ("PAK_IREST2", "6", "1/2/2/4", 0, 1),
            ("BASE_END_PAK", "4", "1/7/10/4", 0, 0),
            ("BASE_END_PAK", "6", "1/7/10/4", 0, 0),
        ]
    else:
        expected_results = [
            ("CONTROL_ONBOARD", "2", "1/7/10/4", 0, 1),
            ("CONTROL_PAK", "4", "1/7/10/4", 0, 1),
            ("CONTROL_PAK", "6", "1/7/10/4", 0, 1),
            ("PAK_SENSE2", "4", "1/2/10/4", 1, 1),
            ("PAK_SENSE2", "6", "1/2/10/4", 0, 1),
            ("BASE_END_PAK", "4", "1/7/10/4", 0, 0),
            ("BASE_END_PAK", "6", "1/7/10/4", 0, 0),
        ]
    conditions: list[tuple[str, str, int]] = []
    for tag, chip, fields_expected, write_attempted, full in expected_results:
        rows = [row for row in records.get(tag, []) if row.get("chip") == chip]
        if len(rows) != 1:
            errors.append(f"expected one {tag} result for selector {chip}, found {len(rows)}")
            continue
        row = rows[0]
        if (row.get("fields") != fields_expected or row.get("write_attempted") != str(write_attempted) or
                row.get("write_ok") != "1" or row.get("domain_ok") != "1" or row.get("full") != str(full) or
                row.get("pass") != "1"):
            errors.append(f"{tag} selector {chip} does not match its required timing/write outcome")
        if new_retention_policy:
            expected_retention = "1" if tag == "PAK_EREST2" else "0"
            if row.get("retention_check") != expected_retention:
                errors.append(f"{tag} selector {chip} has the wrong long-dwell retention policy")
        for key in ("mm", "mm_cached", "dwell_1s_mm", "dwell_10s_mm", "dwell_60s_mm", "pi_bad", "sp_bad"):
            if row.get(key) != "0":
                errors.append(f"{tag} selector {chip} has nonzero {key}")
        try:
            pi_status = int(row["pi_status"], 16)
            sp_status = int(row["sp_status"], 16)
            if pi_status & 0x4:
                errors.append(f"{tag} selector {chip} reports a PI DMA error")
            if sp_status & 0xC:
                errors.append(f"{tag} selector {chip} reports an unfinished SP DMA")
        except (KeyError, ValueError):
            errors.append(f"{tag} selector {chip} is missing DMA status")
        if row.get("ri_rerror", "").count(":") != 1:
            errors.append(f"{tag} selector {chip} has malformed RI RERROR evidence")
        else:
            before_error, after_error = row["ri_rerror"].split(":")
            if before_error != after_error:
                errors.append(f"{tag} selector {chip} changed RI RERROR during measurement")
        conditions.append((tag, chip, 7 if full else 3))

    try_records = {(row.get("tag"), row.get("chip")): row for row in tries}
    expected_try_keys = {(tag, chip) for tag, chip, _ in conditions}
    expected_try_sequence = [(tag, chip) for tag, chip, _ in conditions]
    actual_try_sequence = [(row.get("tag"), row.get("chip")) for row in tries]
    if (len(try_records) != len(tries) or set(try_records) != expected_try_keys or
            actual_try_sequence != expected_try_sequence):
        errors.append("TRY records do not match the paired control, candidate, and restored control sequence")
    if is_v3:
        expected_try_values = {
            ("STAGE_PAK_SENSE2", "4"): "040a0810",
            ("STAGE_PAK_IREST2", "4"): "04080810",
            ("PAK_EREST2", "4"): "08080810",
        }
        for key, expected_ras in expected_try_values.items():
            if try_records.get(key, {}).get("ras") != expected_ras:
                errors.append(f"selector {key[1]} TRY record for {key[0]} does not carry {expected_ras}")
        stage_tags = ("STAGE_PAK_SENSE2", "STAGE_PAK_IREST2", "PAK_EREST2")
        for tag in stage_tags:
            if len([row for row in records.get(tag, []) if row.get("write_attempted") == "1"]) != 1:
                errors.append(f"capture does not contain exactly one {tag} selector-4 write")
        if len([row for tag in stage_tags for row in records.get(tag, [])
                if row.get("write_attempted") == "1"]) != 3:
            errors.append("capture does not contain exactly two passing stage writes and one new candidate write")
    elif is_v2:
        if try_records.get(("STAGE_PAK_SENSE2", "4"), {}).get("ras") != "040a0810":
            errors.append("selector 4 stage TRY record does not carry the passing sense-2 value")
        if try_records.get(("PAK_IREST2", "4"), {}).get("ras") != "04080810":
            errors.append("selector 4 candidate TRY record does not carry the one-field implicit-restore value")
        for tag in ("STAGE_PAK_SENSE2", "PAK_IREST2"):
            if len([row for row in records.get(tag, []) if row.get("write_attempted") == "1"]) != 1:
                errors.append(f"capture does not contain exactly one {tag} selector-4 write")
        if len([row for tag in ("STAGE_PAK_SENSE2", "PAK_IREST2")
                for row in records.get(tag, []) if row.get("write_attempted") == "1"]) != 2:
            errors.append("capture does not contain exactly one stage write and one new candidate write")
    else:
        if try_records.get(("PAK_SENSE2", "4"), {}).get("ras") != "040a0810":
            errors.append("selector 4 TRY record does not carry the one-field candidate value")
        if len([row for row in records.get("PAK_SENSE2", []) if row.get("write_attempted") == "1"]) != 1:
            errors.append("capture does not contain exactly one candidate timing write")
    if records.get("PREFLIGHT"):
        errors.append("candidate readback preflight failed before measurement")

    restore = one("RESTORE")
    if (restore.get("fields") != "1/7/10/4" or restore.get("rb4") != "1" or restore.get("rb6") != "1" or
            restore.get("pass") != "1" or restore.get("mm4") != "0" or restore.get("mm6") != "0" or
            restore.get("pi4") != "0" or restore.get("pi6") != "0"):
        errors.append("Pak boot-timing restoration or integrity verification failed")
    final = records.get("FINAL", [])
    if {row.get("chip") for row in final} != expected_chips or len(final) != 4:
        errors.append("final timing readback does not contain selectors 0, 2, 4, and 6 exactly once")
    for row in final:
        if row.get("ras") != "040a1c10" or row.get("boot") != "040a1c10" or row.get("match") != "1":
            errors.append(f"selector {row.get('chip', '?')} did not finish at boot timing")

    byte_counts = {
        "hit": 8192, "miss": 8192, "fill_miss": 4096, "fill_seq": 65536,
        "pi64k": 65536, "sp64k": 65536, "pi_sp_concurrent": 131072,
    }
    expected_timing_keys = {
        (chip, tag, metric)
        for tag, chip, reps in conditions
        for metric in byte_counts
    }
    sample_rows = records.get("SAMPLE", [])
    timing_rows = records.get("TIMING", [])
    sample_by_key = {(r.get("chip"), r.get("tag"), r.get("metric")): r for r in sample_rows}
    timing_by_key = {(r.get("chip"), r.get("tag"), r.get("metric")): r for r in timing_rows}
    if len(sample_by_key) != len(sample_rows) or set(sample_by_key) != expected_timing_keys:
        errors.append("raw timing sample set is incomplete, duplicated, or unexpected")
    if len(timing_by_key) != len(timing_rows) or set(timing_by_key) != expected_timing_keys:
        errors.append("timing summary set is incomplete, duplicated, or unexpected")
    for tag, chip, reps in conditions:
        for metric, byte_count in byte_counts.items():
            key = (chip, tag, metric)
            sample = sample_by_key.get(key, {})
            timing = timing_by_key.get(key, {})
            try:
                windows = [int(value) for value in sample["windows"].split(":")]
                if (sample.get("reps") != str(reps) or len(windows) != reps or
                        any(value <= 0 for value in windows) or int(sample["bytes"]) != byte_count):
                    raise ValueError
                ordered = sorted(windows)
                p50 = ordered[(reps - 1) // 2]
                p95 = ordered[-1]
                mbps_x100 = (byte_count * 46875000 * 100) // (p50 * 1000000)
                if (int(timing["bytes"]) != byte_count or int(timing["p50_ticks"]) != p50 or
                        int(timing["p95_desc_ticks"]) != p95 or int(timing["mbps_x100"]) != mbps_x100):
                    errors.append(f"{tag} selector {chip} {metric} summary differs from raw windows")
            except (KeyError, ValueError):
                errors.append(f"{tag} selector {chip} {metric} raw windows or timing summary are invalid")

    return {
        "schema": ("t64_rdram_ras_write_strict_v3" if is_v3 else
                   "t64_rdram_ras_write_strict_v2" if is_v2 else "t64_rdram_ras_write_strict_v1"),
        "passed": not errors,
        "errors": errors,
        "emit_line_count": count,
        "emit_crc32": f"{crc:08x}",
        "done": done,
        "checks": {
            "start_rom": (start or {}).get("rom"),
            "timing_write_records": sum(
                1 for tag in (("STAGE_PAK_SENSE2", "STAGE_PAK_IREST2", "PAK_EREST2") if is_v3 else
                              ("STAGE_PAK_SENSE2", "PAK_IREST2") if is_v2 else ("PAK_SENSE2",))
                for row in records.get(tag, []) if row.get("write_attempted") == "1"
            ),
            "measurement_conditions": [f"{tag}:{chip}" for tag, chip, _ in conditions],
            "safe_island": addr,
            "timing_sample_records": len(sample_rows),
        },
    }


def verify_ras_capture(path: Path, expected_build_id: str | None = None) -> dict:
    capture_text = path.read_text(encoding="utf-8", errors="replace")
    if any(marker.decode() in capture_text for marker in RAS_WRITE_ROM_MARKERS):
        return verify_ras_write_capture(path, expected_build_id=expected_build_id)
    errors: list[str] = []
    crc = 0
    count = 0
    records: dict[str, list[dict[str, str]]] = {}
    done: dict[str, str] | None = None
    starts = 0
    tries = 0
    for raw in path.read_text(encoding="utf-8").splitlines(keepends=True):
        _, body = raw.split(" ", 1) if " " in raw else ("", raw)
        if not body.startswith("T64RAS,"):
            continue
        tag, fields = ras_fields(body)
        if tag == "DONE":
            if done is not None:
                errors.append("multiple DONE records")
            done = fields
            continue
        if tag == "START":
            starts += 1
            continue
        if tag == "TRY":
            tries += 1
            continue
        if tag == "ERROR" or tag == "AUX_IDLE":
            continue
        crc = crc32_update(crc, (body.rstrip("\r\n") + "\n").encode("utf-8"))
        count += 1
        records.setdefault(tag, []).append(fields)

    if starts != 1:
        errors.append(f"expected one START record, found {starts}")
    if done is None:
        errors.append("missing DONE record")
    else:
        if done.get("status") != "passed":
            errors.append(f"DONE status is {done.get('status', 'missing')}")
        if done.get("lines") != str(count):
            errors.append(f"DONE line count {done.get('lines', 'missing')} != {count}")
        if done.get("crc32", "").lower() != f"{crc:08x}":
            errors.append(f"DONE CRC {done.get('crc32', 'missing')} != {crc:08x}")

    meta = (records.get("META") or [{}])[0]
    addr = (records.get("ADDR") or [{}])[0]
    baseline = (records.get("BASELINE") or [{}])[0]
    canary = (records.get("ISLAND_CANARY") or [{}])[0]
    if meta.get("memory_size") != str(8 * 1024 * 1024):
        errors.append("expected 8 MiB RDRAM")
    if meta.get("pak") != "1":
        errors.append("capture is not the Pak configuration")
    address_limits = {
        "heap_end": 0x00080000,
        "text_end": 0x00080000,
        "data_end": 0x00080000,
        "bss_end": 0x00080000,
        "ovh_buf": 0x00080000,
        "canary": 0x00080000,
    }

    for key, limit in address_limits.items():
        try:
            if int(addr[key], 16) >= limit:
                errors.append(f"{key} is outside the chip-0 low-memory area")
        except (KeyError, ValueError):
            errors.append(f"missing or invalid ADDR.{key}")
    try:
        heap_top = int(addr["heap_top"], 16)
        stack = int(addr["stack"], 16)
        if heap_top != 0x00080000:
            errors.append(f"heap_top {heap_top:08x} != 00080000")
        if not 0x00080000 <= stack < 0x00200000:
            errors.append(f"stack {stack:08x} is outside chip 0")
    except (KeyError, ValueError):
        errors.append("missing or invalid heap_top/stack ADDR fields")

    regs = records.get("REG", [])
    expected_chips = {"0", "2", "4", "6"}
    if {r.get("chip") for r in regs} != expected_chips or len(regs) != 4:
        errors.append("REG inventory does not contain selectors 0, 2, 4, and 6 exactly once")
    for reg in regs:
        if reg.get("ras") != "040a1c10" or reg.get("expected") != "040a1c10" or reg.get("match") != "1":
            errors.append(f"selector {reg.get('chip', '?')} is not at the expected IPL3 RAS value")
    if baseline.get("read_only") != "1" or baseline.get("pass") != "1":
        errors.append("read-only baseline record is missing or failed")
    if canary.get("pass") != "1" or canary.get("words") != "64":
        errors.append("chip-0 canary check missing or failed")
    if tries:
        errors.append(f"read-only inventory unexpectedly contains {tries} timing-write TRY records")

    return {
        "schema": "t64-rdram-ras-strict-v1",
        "passed": not errors,
        "errors": errors,
        "emit_line_count": count,
        "emit_crc32": f"{crc:08x}",
        "done": done,
        "records": records,
        "checks": {
            "start_count": starts,
            "timing_write_try_count": tries,
            "selectors": sorted(expected_chips),
            "safe_island": addr,
        },
    }


def verify_ras_run_artifacts(display_path: Path, raw_path: Path, run_meta_path: Path,
                             expected_build_id: str | None = None) -> dict:
    """Require raw-byte session binding as well as the guest's strict RAS capture checks."""
    errors: list[str] = []
    try:
        run_meta = json.loads(run_meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        run_meta = {}
        errors.append(f"cannot read run metadata for capture binding: {exc}")
    if not isinstance(run_meta, dict) or run_meta.get("schema") != RAS_WRITE_RUN_SCHEMA:
        errors.append("run metadata does not use the marker-bound RAS run schema")
    binding = validate_runner_capture_binding(raw_path, run_meta if isinstance(run_meta, dict) else {})
    if not binding.get("passed"):
        errors.extend(f"capture binding: {error}" for error in binding.get("errors", []))
    display = run_meta.get("capture_log") if isinstance(run_meta, dict) else None
    if not isinstance(display, dict) or display.get("path") != display_path.name or not display_path.is_file():
        errors.append("timestamped display capture is missing or differs from run metadata")
    elif (display.get("bytes") != display_path.stat().st_size or
          display.get("sha256") != file_sha256(display_path)):
        errors.append("timestamped display capture size or SHA-256 differs from run metadata")
    # Verify guest records from the unchanged child bytes; the display log is derivative.
    try:
        strict = verify_ras_capture(raw_path, expected_build_id=expected_build_id)
    except UnicodeDecodeError as exc:
        strict = {"schema": "t64_rdram_ras_write_strict_v2", "passed": False,
                  "errors": [f"raw capture is not valid UTF-8 text: {exc}"]}
    errors.extend(strict.get("errors", []))
    return {
        **strict,
        "schema": "t64_rdram_ras_run_strict_v2",
        "passed": not errors,
        "errors": errors,
        "capture_binding": binding,
    }


def _write_exclusive_bytes(path: Path, data: bytes) -> None:
    with path.open("xb") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def _q6_dump(port: str, address: int, length: int, destination: Path,
             log_path: Path, *, timeout: float = 120.0) -> dict:
    cp = live.deployer_cmd(port, ["dump", hex(address), hex(length), str(destination)], timeout=timeout)
    _write_exclusive_bytes(log_path, (cp.stdout + cp.stderr).encode("utf-8", errors="replace"))
    raw = destination.read_bytes() if destination.is_file() else b""
    return {
        "returncode": cp.returncode,
        "path": destination.name,
        "bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest() if raw else "",
        "log_path": log_path.name,
        "log_sha256": file_sha256(log_path),
        "log_bytes": log_path.stat().st_size,
    }


def _q6_readbacks(port: str, rom: Path, output: Path) -> dict:
    """Read the post-DONE ROM, capture range and SRAM mailbox using the current host protocol."""
    result: dict = {"status": "starting", "capture_offset": Q6_CAPTURE_OFFSET,
                    "capture_bytes_expected": Q6_CAPTURE_BYTES, "mailbox_bytes_expected": Q6_MAILBOX_BYTES}
    rom_readback = output / "rom_readback.bin"
    capture = output / "capture.bin"
    save_readback = output / "save_readback.sav"
    result["rom"] = _q6_dump(port, 0, rom.stat().st_size, rom_readback, output / "rom_readback.log")
    result["capture"] = _q6_dump(port, Q6_CAPTURE_OFFSET, Q6_CAPTURE_BYTES, capture,
                                 output / "capture_readback.log")

    save_cp = live.deployer_cmd(port, ["download", "save", str(save_readback)], timeout=120)
    _write_exclusive_bytes(output / "save_readback.log",
                           (save_cp.stdout + save_cp.stderr).encode("utf-8", errors="replace"))
    save_bytes = save_readback.read_bytes() if save_readback.is_file() else b""
    result["save"] = {
        "returncode": save_cp.returncode,
        "path": save_readback.name,
        "bytes": len(save_bytes),
        "sha256": hashlib.sha256(save_bytes).hexdigest() if save_bytes else "",
        "log_path": "save_readback.log",
        "log_sha256": file_sha256(output / "save_readback.log"),
        "log_bytes": (output / "save_readback.log").stat().st_size,
    }
    mailbox = save_bytes[:Q6_MAILBOX_BYTES]
    if mailbox:
        _write_exclusive_bytes(output / "mailbox.bin", mailbox)
    result["mailbox"] = {
        "path": "mailbox.bin",
        "bytes": len(mailbox),
        "sha256": hashlib.sha256(mailbox).hexdigest() if mailbox else "",
    }

    rom_bytes = rom.read_bytes()
    readback_bytes = rom_readback.read_bytes() if rom_readback.is_file() else b""
    capture_bytes = capture.read_bytes() if capture.is_file() else b""
    normalized = output / "rom_readback.normalized.z64"
    if len(readback_bytes) == len(rom_bytes):
        image = bytearray(readback_bytes)
        lo, hi = Q6_CAPTURE_OFFSET, Q6_CAPTURE_OFFSET + Q6_CAPTURE_BYTES
        image[lo:hi] = rom_bytes[lo:hi]
        _write_exclusive_bytes(normalized, bytes(image))
    normalized_bytes = normalized.read_bytes() if normalized.is_file() else b""
    result["normalized_rom"] = {
        "path": normalized.name,
        "bytes": len(normalized_bytes),
        "sha256": hashlib.sha256(normalized_bytes).hexdigest() if normalized_bytes else "",
    }
    outside_matches = (len(readback_bytes) == len(rom_bytes) and
                       normalized_bytes == rom_bytes)
    result["capture_matches_rom_payload"] = (
        len(capture_bytes) == Q6_CAPTURE_BYTES and
        len(readback_bytes) == len(rom_bytes) and
        capture_bytes == readback_bytes[Q6_CAPTURE_OFFSET:Q6_CAPTURE_OFFSET + Q6_CAPTURE_BYTES]
    )
    result["outside_reserved_interval_matches"] = outside_matches
    result["status"] = "passed" if (
        result["rom"]["returncode"] == 0 and result["rom"]["bytes"] == len(rom_bytes) and
        result["capture"]["returncode"] == 0 and result["capture"]["bytes"] == Q6_CAPTURE_BYTES and
        result["save"]["returncode"] == 0 and len(mailbox) == Q6_MAILBOX_BYTES and
        result["capture_matches_rom_payload"] and outside_matches
    ) else "failed"
    return result


def _q6_run_receipt(output: Path, meta: dict, build_receipt: dict,
                    build_receipt_path: Path, probe_identity: dict,
                    args: argparse.Namespace, *, decoded_reuse: bool = False) -> dict:
    template = _read_json_object(ROOT / "benchmarks/n64/q6_integrated_probe/run_receipt.template.json",
                                 "Q6 run receipt template")
    readbacks = meta.get("q6_readbacks", {})
    raw_capture = output / "capture.bin"
    capture_bytes = raw_capture.read_bytes() if raw_capture.is_file() else b""
    usb_path = output / "usb_raw.bin"
    usb_bytes = usb_path.read_bytes() if usb_path.is_file() else b""
    mailbox_path = output / "mailbox.bin"
    mailbox_bytes = mailbox_path.read_bytes() if mailbox_path.is_file() else b""
    save_path = output / "save_readback.sav"
    save_bytes = save_path.read_bytes() if save_path.is_file() else b""
    park_path = output / "park_rom_readback.z64"
    park_bytes = park_path.read_bytes() if park_path.is_file() else b""
    prereg_path = ((build_receipt_path.parent / "decoded_reuse_preregistration.json") if decoded_reuse else
                   ROOT / "benchmarks/n64/q6_integrated_probe/preregistration.json")
    prereg = _read_json_object(prereg_path, "Q6 preregistration")
    run = dict(template)
    run.update({
        "schema": Q6_DECODED_REUSE_RUN_SCHEMA if decoded_reuse else Q6_RUN_SCHEMA,
        "domain": "PHYS",
        "data_status": "UNCLEAN",
        "started_at_utc": meta.get("started_utc", ""),
        "runner_session_id": meta.get("runner_session_id", ""),
        "run_token": (Q6_DONE_LINE_RE.fullmatch((meta.get("q6_done_lines") or [""])[0]).group(2)
                      if len(meta.get("q6_done_lines", [])) == 1 and
                      Q6_DONE_LINE_RE.fullmatch(meta["q6_done_lines"][0]) else ""),
        "raw_sha256": hashlib.sha256(capture_bytes).hexdigest() if capture_bytes else "",
        "raw_bytes": len(capture_bytes),
        "capture_path": "capture.bin",
        "capture_sha256": hashlib.sha256(capture_bytes).hexdigest() if capture_bytes else "",
        "rom_sha256": meta.get("rom_sha256", ""),
        "rom_readback_sha256": readbacks.get("normalized_rom", {}).get("sha256", ""),
        "rom_readback_path": "rom_readback.bin",
        "rom_readback_raw_sha256": readbacks.get("rom", {}).get("sha256", ""),
        "rom_readback_normalized_path": "rom_readback.normalized.z64",
        "build_receipt_sha256": file_sha256(build_receipt_path),
        "preregistration_sha256": probe_identity["preregistration_sha256"],
        "state_comparator_sha256": probe_identity["state_comparator_sha256"],
        "usb_path": "usb_raw.bin",
        "usb_sha256": hashlib.sha256(usb_bytes).hexdigest() if usb_bytes else "",
        "mailbox_path": "mailbox.bin",
        "mailbox_sha256": hashlib.sha256(mailbox_bytes).hexdigest() if mailbox_bytes else "",
        "mailbox_source_path": "save_readback.sav",
        "mailbox_source_sha256": hashlib.sha256(save_bytes).hexdigest() if save_bytes else "",
        "mailbox_source_bytes": len(save_bytes),
        "lock_receipt_ref": "session_stderr.log",
        "operator_session_ref": "run_meta.json",
        "console_id": args.console_identity,
        "cart_id": meta.get("cart_identity", "unknown"),
        "expansion_pak_id": args.expansion_pak_identity,
        "quiet_window_ref": "usb_raw.bin",
        "park_restore_ref": "session_stderr.log",
        "park_rom_readback_path": "park_rom_readback.z64",
        "park_rom_readback_sha256": hashlib.sha256(park_bytes).hexdigest() if park_bytes else "",
        "park_rom_sha256": probe_identity["external_helpers"]["park_rom"]["sha256"],
        "helpers_sha256": probe_identity["host_helpers_sha256"],
        "external_helpers": probe_identity["external_helpers"],
        "apparatus": {
            "console_region": args.console_region,
            "cart_firmware_sha256": args.cart_firmware_sha256,
            "cart_gateware_sha256": args.cart_gateware_sha256,
            "nominal_count_hz": 46_875_000,
            "external_clock_calibration": args.external_clock_calibration,
        },
    })
    path = output / "run.json"
    _write_exclusive_bytes(path, (json.dumps(run, indent=2, sort_keys=True) + "\n").encode())
    return run


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rom", type=Path, required=True)
    ap.add_argument("--expect-sha", required=True, help="expected ROM sha256 (from the build receipt)")
    ap.add_argument("--done-prefix", required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--build-receipt", type=Path,
                    help="registered build_receipt.json; required for every physical run")
    ap.add_argument("--offline-preflight", action="store_true",
                    help="validate ROM, receipt, source hashes and output paths, then stop before SC64 lock guard")
    ap.add_argument("--scope", choices=("legacy-diagnostic",), help=argparse.SUPPRESS)
    ap.add_argument("--wait-lock", type=float, default=300.0)
    ap.add_argument("--session-limit", type=float, default=600.0)
    ap.add_argument("--save-type", default="sram")
    ap.add_argument("--console-identity", default="unknown (not supplied by the operator)")
    ap.add_argument("--console-region", default="unknown")
    ap.add_argument("--expansion-pak-identity", default="unknown")
    ap.add_argument("--cart-firmware-sha256", default="unknown")
    ap.add_argument("--cart-gateware-sha256", default="unknown")
    ap.add_argument("--external-clock-calibration", default="none")
    ap.add_argument("--boot-state", default="unknown before upload; runner starts ROM with --reboot")
    ap.add_argument("--purpose", help="lock-log description")
    args = ap.parse_args()
    if args.scope == "legacy-diagnostic":
        raise SystemExit(
            "legacy-diagnostic physical acquisition is disabled; use the probe-specific offline parsers "
            "for existing captures"
        )

    rom = args.rom.resolve()
    digest = zhash(rom)
    if digest != args.expect_sha:
        raise SystemExit(f"ROM sha256 {digest} != --expect-sha {args.expect_sha}")
    build_receipt_path = None
    build_receipt_sha = None
    build_receipt = None
    runner_sha = None
    if args.build_receipt is not None:
        build_receipt_path = args.build_receipt.resolve()
        try:
            build_receipt = json.loads(build_receipt_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise SystemExit(f"cannot read build receipt: {exc}") from exc
        if not isinstance(build_receipt, dict):
            raise SystemExit("build receipt must be a JSON object")

    try:
        rom_identity_bytes = rom.read_bytes()
    except OSError as exc:
        raise SystemExit(f"cannot read ROM identity metadata: {exc}") from exc
    has_stock_identity = any(signature in rom_identity_bytes for signature in STOCK_ROM_SIGNATURES)
    has_timing_ladder_identity = TIMING_LADDER_ROM_MARKER in rom_identity_bytes
    has_pak_ras_rowpair_identity = PAK_RAS_ROWPAIR_ROM_MARKER in rom_identity_bytes
    has_ras_write_identity = (any(marker in rom_identity_bytes for marker in RAS_WRITE_ROM_MARKERS) and
                              not has_timing_ladder_identity and not has_pak_ras_rowpair_identity)
    has_geometry_identity = GEOMETRY_ROM_MARKER in rom_identity_bytes
    has_cpu_pipeline_identity = CPU_PIPELINE_ROM_MARKER in rom_identity_bytes
    has_rsp_pairing_identity = RSP_PAIRING_ROM_MARKER in rom_identity_bytes
    has_q6_identity = Q6_ROM_MARKER in rom_identity_bytes
    receipt_identifies_stock = (isinstance(build_receipt, dict) and
                                build_receipt.get("schema") == "t64_rdram_stock_build_receipt_v1")
    receipt_identifies_ras_write = (isinstance(build_receipt, dict) and
                                    build_receipt.get("schema") == RAS_WRITE_BUILD_SCHEMA)
    receipt_identifies_geometry = (isinstance(build_receipt, dict) and
                                   build_receipt.get("schema") == GEOMETRY_BUILD_SCHEMA)
    receipt_identifies_rowpair = (isinstance(build_receipt, dict) and
                                  build_receipt.get("schema") == ROWPAIR_BUILD_SCHEMA)
    receipt_identifies_pak_ras_rowpair = (isinstance(build_receipt, dict) and
                                          build_receipt.get("schema") == PAK_RAS_ROWPAIR_BUILD_SCHEMA)
    receipt_identifies_cpu_pipeline = (isinstance(build_receipt, dict) and
                                       build_receipt.get("schema") == CPU_PIPELINE_BUILD_SCHEMA)
    receipt_identifies_rsp_pairing = (isinstance(build_receipt, dict) and
                                      build_receipt.get("schema") == RSP_PAIRING_BUILD_SCHEMA)
    receipt_identifies_q6 = (isinstance(build_receipt, dict) and
                             build_receipt.get("schema") == Q6_BUILD_SCHEMA)
    receipt_identifies_q6_reuse = (isinstance(build_receipt, dict) and
                                   build_receipt.get("schema") == Q6_DECODED_REUSE_BUILD_SCHEMA)
    receipt_identifies_timing_ladder = (isinstance(build_receipt, dict) and
                                        build_receipt.get("schema") == TIMING_LADDER_BUILD_SCHEMA)
    stock_prefix = args.done_prefix == "T64RDRAMSTOCK,DONE"
    ras_write_prefix = args.done_prefix == RAS_WRITE_DONE_PREFIX
    geometry_prefix = args.done_prefix == GEOMETRY_DONE_PREFIX
    rowpair_prefix = args.done_prefix == ROWPAIR_DONE_PREFIX
    pak_ras_rowpair_prefix = args.done_prefix == PAK_RAS_ROWPAIR_DONE_PREFIX
    cpu_pipeline_prefix = args.done_prefix == CPU_PIPELINE_DONE_PREFIX
    rsp_pairing_prefix = args.done_prefix == RSP_PAIRING_DONE_PREFIX
    q6_prefix = args.done_prefix == Q6_DONE_PREFIX
    timing_ladder_prefix = args.done_prefix == TIMING_LADDER_DONE_PREFIX
    is_stock_probe = has_stock_identity or receipt_identifies_stock or stock_prefix
    is_ras_write_probe = has_ras_write_identity or receipt_identifies_ras_write or ras_write_prefix
    is_geometry_probe = has_geometry_identity or receipt_identifies_geometry or geometry_prefix
    has_rowpair_identity = ROWPAIR_ROM_MARKER in rom_identity_bytes
    is_cpu_pipeline_probe = (has_cpu_pipeline_identity or receipt_identifies_cpu_pipeline or
                             cpu_pipeline_prefix)
    is_rsp_pairing_probe = (has_rsp_pairing_identity or receipt_identifies_rsp_pairing or
                            rsp_pairing_prefix)
    is_q6_probe = has_q6_identity or receipt_identifies_q6 or receipt_identifies_q6_reuse or q6_prefix
    is_timing_ladder_probe = (has_timing_ladder_identity or receipt_identifies_timing_ladder or
                              timing_ladder_prefix)
    is_rowpair_probe = has_rowpair_identity or receipt_identifies_rowpair or rowpair_prefix
    is_pak_ras_rowpair_probe = (has_pak_ras_rowpair_identity or receipt_identifies_pak_ras_rowpair or
                                pak_ras_rowpair_prefix)
    if sum((is_stock_probe, is_ras_write_probe, is_geometry_probe, is_rowpair_probe,
            is_pak_ras_rowpair_probe, is_cpu_pipeline_probe, is_rsp_pairing_probe,
            is_q6_probe, is_timing_ladder_probe)) > 1:
        raise SystemExit("ROM identity and receipt select conflicting RDRAM probe types")
    if is_stock_probe and args.done_prefix != "T64RDRAMSTOCK,DONE":
        raise SystemExit("stock RDRAM ROM requires the canonical T64RDRAMSTOCK,DONE prefix")
    if is_stock_probe and not has_stock_identity:
        raise SystemExit("stock RDRAM ROM identity marker is missing")
    if is_ras_write_probe and args.done_prefix != RAS_WRITE_DONE_PREFIX:
        raise SystemExit(f"RAS write ROM requires the canonical {RAS_WRITE_DONE_PREFIX} prefix")
    if is_ras_write_probe and not has_ras_write_identity:
        raise SystemExit("RAS write ROM identity marker is missing")
    if is_ras_write_probe and not receipt_identifies_ras_write:
        raise SystemExit("RAS write physical acquisition requires its committed build receipt")
    if is_geometry_probe and args.done_prefix != GEOMETRY_DONE_PREFIX:
        raise SystemExit(f"geometry ROM requires the canonical {GEOMETRY_DONE_PREFIX} prefix")
    if is_geometry_probe and not has_geometry_identity:
        raise SystemExit("geometry ROM identity marker is missing")
    if is_geometry_probe and not receipt_identifies_geometry:
        raise SystemExit("geometry physical acquisition requires its build receipt")
    if is_rowpair_probe and args.done_prefix != ROWPAIR_DONE_PREFIX:
        raise SystemExit(f"row-pair ROM requires the canonical {ROWPAIR_DONE_PREFIX} prefix")
    if is_rowpair_probe and not has_rowpair_identity:
        raise SystemExit("row-pair ROM identity marker is missing")
    if is_rowpair_probe and not receipt_identifies_rowpair:
        raise SystemExit("row-pair physical acquisition requires its build receipt")
    if is_pak_ras_rowpair_probe and args.done_prefix != PAK_RAS_ROWPAIR_DONE_PREFIX:
        raise SystemExit(f"Pak RAS row-pair ROM requires the canonical {PAK_RAS_ROWPAIR_DONE_PREFIX} prefix")
    if is_pak_ras_rowpair_probe and not has_pak_ras_rowpair_identity:
        raise SystemExit("Pak RAS row-pair ROM identity marker is missing")
    if is_pak_ras_rowpair_probe and not receipt_identifies_pak_ras_rowpair:
        raise SystemExit("Pak RAS row-pair physical acquisition requires its committed build receipt")
    if is_cpu_pipeline_probe and args.done_prefix != CPU_PIPELINE_DONE_PREFIX:
        raise SystemExit(f"CPU pipeline ROM requires the canonical {CPU_PIPELINE_DONE_PREFIX} prefix")
    if is_cpu_pipeline_probe and not has_cpu_pipeline_identity:
        raise SystemExit("CPU pipeline ROM identity marker is missing")
    if is_cpu_pipeline_probe and not receipt_identifies_cpu_pipeline:
        raise SystemExit("CPU pipeline physical acquisition requires its build receipt")
    if is_rsp_pairing_probe and args.done_prefix != RSP_PAIRING_DONE_PREFIX:
        raise SystemExit(f"RSP pairing ROM requires the canonical {RSP_PAIRING_DONE_PREFIX} prefix")
    if is_rsp_pairing_probe and not has_rsp_pairing_identity:
        raise SystemExit("RSP pairing ROM identity marker is missing")
    if is_rsp_pairing_probe and not receipt_identifies_rsp_pairing:
        raise SystemExit("RSP pairing physical acquisition requires its build receipt")
    if is_q6_probe and args.done_prefix != Q6_DONE_PREFIX:
        raise SystemExit(f"Q6 integrated ROM requires the canonical {Q6_DONE_PREFIX} prefix")
    if is_q6_probe and not has_q6_identity:
        raise SystemExit("Q6 integrated ROM identity marker is missing")
    if is_q6_probe and not (receipt_identifies_q6 or receipt_identifies_q6_reuse):
        raise SystemExit("Q6 physical acquisition requires its build receipt")
    if is_timing_ladder_probe and args.done_prefix != TIMING_LADDER_DONE_PREFIX:
        raise SystemExit(f"timing-ladder ROM requires the canonical {TIMING_LADDER_DONE_PREFIX} prefix")
    if is_timing_ladder_probe and not has_timing_ladder_identity:
        raise SystemExit("timing-ladder ROM identity marker is missing")
    if is_timing_ladder_probe and not receipt_identifies_timing_ladder:
        raise SystemExit("timing-ladder acquisition requires its committed build receipt")
    if is_q6_probe and args.save_type != "sram":
        raise SystemExit("Q6 upload requires the recipe's --save-type sram")
    if is_q6_probe and args.session_limit < Q6_CAPTURE_TIMEOUT_SECONDS + 300:
        raise SystemExit("Q6 requires at least 1200 seconds of lock hold time around its 900-second capture window")
    if (is_stock_probe or is_ras_write_probe or is_geometry_probe or is_rowpair_probe or
            is_pak_ras_rowpair_probe or
            is_cpu_pipeline_probe or is_rsp_pairing_probe or is_q6_probe or is_timing_ladder_probe):
        if build_receipt_path is None or build_receipt is None:
            raise SystemExit("--build-receipt is required for the identified physical probe")
        build_receipt_sha = zhash(build_receipt_path)
        runner_sha = zhash(Path(__file__).resolve())
        probe_identity = None
        try:
            if is_timing_ladder_probe:
                probe_identity = validate_timing_ladder_build_receipt(
                    build_receipt, build_receipt_path, rom_path=rom, rom_sha256=digest,
                    runner_sha256=runner_sha or zhash(Path(__file__).resolve()),
                    output_path=args.output,
                )
                build_receipt = {**build_receipt,
                                 "source_commit_full": probe_identity["source_commit_full"],
                                 "timing_ladder_profile": probe_identity["profile"]}
            elif is_ras_write_probe:
                validate_ras_write_build_receipt(
                    build_receipt, build_receipt_path, rom_path=rom, rom_sha256=digest,
                    runner_sha256=runner_sha, output_path=args.output,
                )
            elif is_geometry_probe:
                geometry_identity = validate_geometry_build_receipt(
                    build_receipt, build_receipt_path, rom_path=rom, rom_sha256=digest,
                    output_path=args.output,
                )
                build_receipt = {**build_receipt, "source_commit_full": geometry_identity["source_commit_full"]}
            elif is_rowpair_probe:
                rowpair_identity = validate_rowpair_build_receipt(
                    build_receipt, build_receipt_path, rom_path=rom, rom_sha256=digest,
                    runner_sha256=runner_sha, output_path=args.output,
                )
                build_receipt = {
                    **build_receipt,
                    "source_commit_full": rowpair_identity["source_commit_full"],
                    "case_list_path": rowpair_identity["case_list_path"],
                }
            elif is_pak_ras_rowpair_probe:
                probe_identity = validate_pak_ras_rowpair_build_receipt(
                    build_receipt, build_receipt_path, rom_path=rom, rom_sha256=digest,
                    runner_sha256=runner_sha, output_path=args.output,
                )
                build_receipt = {
                    **build_receipt,
                    "source_commit_full": probe_identity["source_commit_full"],
                    "case_list_path": probe_identity["case_list_path"],
                    "preregistration_path": probe_identity["preregistration_path"],
                }
            elif is_cpu_pipeline_probe:
                probe_identity = validate_cpu_pipeline_build_receipt(
                    build_receipt, build_receipt_path, rom_path=rom, rom_sha256=digest,
                    output_path=args.output,
                )
                build_receipt = {**build_receipt,
                                 "source_commit_full": probe_identity["source_commit_full"]}
                build_receipt_sha = probe_identity["receipt_sha256"]
            elif is_rsp_pairing_probe:
                probe_identity = validate_rsp_pairing_build_receipt(
                    build_receipt, build_receipt_path, rom_path=rom, rom_sha256=digest,
                    output_path=args.output,
                )
                build_receipt = {**build_receipt,
                                 "source_commit_full": probe_identity["source_commit_full"],
                                 "case_list_path": probe_identity["case_list_path"]}
                build_receipt_sha = probe_identity["receipt_sha256"]
            elif is_q6_probe:
                if receipt_identifies_q6_reuse:
                    probe_identity = validate_q6_decoded_reuse_build_receipt(
                        build_receipt, build_receipt_path, rom_path=rom, rom_sha256=digest,
                        output_path=args.output, runner_sha256=runner_sha or zhash(Path(__file__).resolve()),
                    )
                else:
                    probe_identity = validate_q6_build_receipt(
                        build_receipt, build_receipt_path, rom_path=rom, rom_sha256=digest,
                        output_path=args.output, runner_sha256=runner_sha or zhash(Path(__file__).resolve()),
                    )
                build_receipt = {**build_receipt,
                                 "source_commit_full": probe_identity["source_commit_full"]}
            else:
                validate_stock_build_receipt(
                    build_receipt, build_receipt_path, rom_path=rom, rom_sha256=digest,
                    runner_sha256=runner_sha, output_path=args.output,
                )
        except StockPreflightError as exc:
            raise SystemExit(f"physical probe build preflight failed: {exc}") from exc
    else:
        raise SystemExit(
            "physical acquisition requires the stock RDRAM build receipt or a dedicated RAS write build receipt"
        )
    is_tick_probe = is_cpu_pipeline_probe or is_rsp_pairing_probe
    is_supported_probe = (is_stock_probe or is_ras_write_probe or is_geometry_probe or
                          is_rowpair_probe or is_pak_ras_rowpair_probe or is_tick_probe or
                          is_q6_probe or is_timing_ladder_probe)
    purpose = args.purpose or (
        "RDRAM Pak explicit-restore 4-to-2 timing write" if is_ras_write_probe else
        "Expansion Pak RAS row-pair one-boot probe" if is_pak_ras_rowpair_probe else
        "RDRAM matched row-pair locality probe" if is_rowpair_probe else
        "VR4300 CPU pipeline identification probe" if is_cpu_pipeline_probe else
        "RSP vector-unit dual-issue and hazard identification probe" if is_rsp_pairing_probe else
        "Q6 PI/RSP overlap pilot" if is_q6_probe else
        "RDRAM one-field timing ladder" if is_timing_ladder_probe else
        "RDRAM geometry/CPU-cache/SP/PI contention comparison" if is_geometry_probe else
        "read-only RDRAM timing"
    )
    out = args.output.resolve()
    if out.exists():
        raise SystemExit(f"capture is create-only; output exists: {out}")

    helper_hashes = None
    if is_tick_probe:
        if os.environ.get("T64_SC64_LOCK_PATH", "/tmp/tensor64-sc64-supervisor.lock") != "/tmp/tensor64-sc64-supervisor.lock":
            raise SystemExit("Tick physical acquisition requires the shared SC64 lock at its canonical path")
        if os.environ.get("T64_SC64_TEARDOWN_PARK", "1") == "0":
            raise SystemExit("Tick physical acquisition requires normal park-ROM teardown")
        try:
            helper_hashes = probe_helper_hashes("cpu_pipeline" if is_cpu_pipeline_probe else "rsp_pairing")
        except StockPreflightError as exc:
            raise SystemExit(f"Tick helper preflight failed: {exc}") from exc

    # ROM, build, case list, and private capture path are verified before the guard.
    if args.offline_preflight:
        print(f"OFFLINE PREFLIGHT PASS: {rom} sha256={digest}")
        print(f"profile={build_receipt.get('configuration', {}).get('profile')} build_id={build_receipt.get('build_id')}")
        if is_timing_ladder_probe:
            print("evidence=HOST cleanliness=UNCLEAN; residuals are recorded in the build receipt and run_command.txt")
        print("validated receipt, committed sources, symbols, ROM identity, and private capture path")
        print("stopped before live.guard(); no SC64 lock, console, upload, or physical run was attempted")
        return 0
    live.guard()

    receipt_runner_sha = build_receipt.get("physical_runner_sha256")
    run_meta_runner_sha = (runner_sha if is_tick_probe else
                           receipt_runner_sha if (is_stock_probe or is_ras_write_probe) else runner_sha)
    meta: dict = {"schema": Q6_RUN_SCHEMA if is_q6_probe else
                  CPU_PIPELINE_RUN_SCHEMA if is_cpu_pipeline_probe else
                  RSP_PAIRING_RUN_SCHEMA if is_rsp_pairing_probe else
                  TIMING_LADDER_RUN_SCHEMA if is_timing_ladder_probe else
                  PAK_RAS_ROWPAIR_RUN_SCHEMA if is_pak_ras_rowpair_probe else
                  RAS_WRITE_RUN_SCHEMA if is_ras_write_probe else
                  ROWPAIR_RUN_SCHEMA if is_rowpair_probe else
                  GEOMETRY_RUN_SCHEMA if is_geometry_probe else STOCK_SCHEMA,
                  "rom": str(rom), "rom_sha256": digest, "rom_bytes": rom.stat().st_size,
                  "rom_size": rom.stat().st_size,
                  "done_prefix": args.done_prefix,
                  "candidate_source_commit": build_receipt["source_commit_full"],
                  "build_receipt_path": str(build_receipt_path),
                  "build_receipt_sha256": build_receipt_sha,
                  "build_receipt_file_sha256": zhash(build_receipt_path),
                  "runner_path": "scripts/run_rdram_probe_physical.py", "runner_sha256": run_meta_runner_sha,
                  **({"runner_executed_sha256": runner_sha}
                     if run_meta_runner_sha != runner_sha else {}),
                  **({"case_list_path": build_receipt.get("case_list_path"),
                      "case_list_sha256": build_receipt.get("case_list_sha256")}
                     if (is_rowpair_probe or is_pak_ras_rowpair_probe) else {}),
                  **({"preregistration_path": build_receipt.get("preregistration_path"),
                      "preregistration_sha256": build_receipt.get("preregistration_sha256")}
                     if is_pak_ras_rowpair_probe else {}),
                  "host": platform.node(), "deployer_version": deployer_version(),
                  "session_limit_seconds": args.session_limit, "status": "starting"}
    meta.update(repo_commit=repo_commit(), uploaded=False, physical_run_performed=False)
    if is_q6_probe:
        meta.update({
            "started_utc": None,
            "finished_utc": None,
            "capture_window_seconds": Q6_CAPTURE_TIMEOUT_SECONDS,
            "passive_listener": False,
            "console_identity": args.console_identity,
            "console_region": args.console_region,
            "expansion_pak_identity": args.expansion_pak_identity,
            "cart_firmware_sha256": args.cart_firmware_sha256,
            "cart_gateware_sha256": args.cart_gateware_sha256,
            "nominal_count_hz": 46_875_000,
            "external_clock_calibration": args.external_clock_calibration,
            "state_comparator_sha256": probe_identity["state_comparator_sha256"],
            "helpers_sha256": probe_identity["host_helpers_sha256"],
            "external_helpers": probe_identity["external_helpers"],
            "verifier_path": "benchmarks/n64/q6_integrated_probe/verify_capture.py",
        })
    if is_tick_probe:
        verifier_rel = ("benchmarks/n64/cpu_pipeline_ident_probe/verify_capture.py"
                        if is_cpu_pipeline_probe else
                        "benchmarks/n64/rsp_pairing_ident_probe/verify_capture.py")
        meta.update({
            "build_id": build_receipt["build_id"],
            "source_commit": build_receipt["source_commit_full"],
            "console_identity": args.console_identity,
            "cart_identity": "unknown until SC64 identity handshake",
            "boot_state": args.boot_state,
            "shared_lock_path": "/tmp/tensor64-sc64-supervisor.lock",
            "helpers_sha256": helper_hashes,
            "passive_listener": False,
            "started_utc": None,
            "finished_utc": None,
            "runner_session_marker_created_at": None,
            "listener_started_at": None,
            "apparatus": {
                "console_region": "unknown",
                "console_board": "unknown",
                "cpu_markings": "unknown",
                "cart_firmware": "unknown",
                "cart_gateware": "unknown",
                "ambient_thermal": "unknown",
                "host_usb_state": "unknown",
                "external_clock_calibration": "unknown",
                "stop_condition": args.done_prefix,
                "recovery_behavior": "record guest crash/error and preserve capture; no worker recovery action",
            },
            "clock_assumption": (
                "CP0 Count is preserved as raw guest ticks; no frequency conversion or calibration is claimed."
                if is_cpu_pipeline_probe else
                "The nominal 3/4 RSP-clock-to-CPU-Count conversion is for later analysis only; "
                "no external calibration is claimed."
            ),
            "logging_conditions": (
                "Passive USB debug byte listener; the guest reports Count rows after timed sections; "
                "raw transport bytes are retained unedited."
            ),
            "verifier_path": verifier_rel,
            "verifier_sha256": helper_hashes[verifier_rel],
        })
        if is_cpu_pipeline_probe:
            meta.update({
                "prereg_sha256": build_receipt["prereg_sha256"],
                "prereg_commit": probe_identity["prereg_commit"],
                "prereg_commit_time_unix": probe_identity["prereg_commit_time_unix"],
                "case_sha256": build_receipt["case_sha256"],
                "source_sha256": build_receipt["source_sha256"],
                "toolchain_sha256": build_receipt["toolchain_sha256"],
                "build_log_sha256": build_receipt["build_log_sha256"],
            })
        else:
            meta.update({
                "freeze_commit": probe_identity["freeze_commit"],
                "predictions_sha256": probe_identity["predictions_sha256"],
                "preregistration_sha256": probe_identity["preregistration_sha256"],
                "case_list_path": probe_identity["case_list_path"],
                "case_list_sha256": probe_identity["case_list_sha256"],
                "case_list_file_sha256": probe_identity["case_list_file_sha256"],
                "elf_sha256": build_receipt["elf_sha256"],
                "toolchain_sha256": build_receipt["toolchain_sha256"],
                "build_log_sha256": build_receipt["build_log_sha256"],
                "source_files_sha256": build_receipt["source_files_sha256"],
            })
    session_started = None
    proc = None
    terminal = None
    raw_capture = None
    rowpair_aux_idle_ready_seen = False
    pak_ras_rowpair_aux_idle_ready_seen = False
    terminal_observed_monotonic = None
    teardown_started_monotonic = None
    session_action = f"probe capture {rom.parent.name}/{rom.name}; <={int(args.session_limit)}s; {purpose}"
    if is_rowpair_probe or is_pak_ras_rowpair_probe or is_tick_probe or is_q6_probe:
        session_context = _recorded_rowpair_session(
            session_action, wait_timeout=args.wait_lock, hold_timeout=args.session_limit,
            output_path=out, meta=meta,
            park_readback_path=out / "park_rom_readback.z64" if is_q6_probe else None,
        )
    else:
        session_context = sc64_session(session_action, wait_timeout=args.wait_lock,
                                       hold_timeout=args.session_limit,
                                       preflight_ping=True, teardown_reboot=True)
    with session_context as session:
        out.mkdir(parents=True, exist_ok=False)
        session_started = time.monotonic()
        meta["start"] = stamps()
        if is_q6_probe:
            meta["started_utc"] = utc_iso()
        if is_tick_probe:
            meta["started_utc"] = utc_iso()

        def save() -> None:
            tmp = out / "run_meta.json.tmp"
            tmp.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            tmp.replace(out / "run_meta.json")

        save()
        try:
            session_identity = session.identify()
            if is_q6_probe or is_tick_probe:
                meta["cart_identity"] = session_identity or "unknown"
                meta["cart_identity_handshake"] = session_identity
            else:
                meta["console_identity"] = session_identity
            meta["console_id_expected"] = "SC64A9NQ69"
            port = live.choose_port()
            meta["port"] = port
            save()
            upload_save_type = "none" if is_tick_probe else args.save_type
            cp = live.deployer_cmd(port, ["upload", "--reboot", "--save-type", upload_save_type, "--no-shadow", str(rom)],
                                   timeout=120)
            upload_log = out / "upload.log"
            upload_log.write_text(cp.stdout + cp.stderr, encoding="utf-8")
            if is_supported_probe:
                meta["upload"] = {"returncode": cp.returncode,
                                  "status": "passed" if cp.returncode == 0 else "failed",
                                  "log_path": upload_log.name, "log_sha256": zhash(upload_log),
                                  "log_bytes": upload_log.stat().st_size}
            if cp.returncode:
                save()
                raise RuntimeError("SC64 upload failed; see upload.log")
            if is_supported_probe:
                meta["uploaded"] = True
            save()

            raw_path = out / "usb_raw.bin"
            session_id = str(uuid.uuid4())
            if is_tick_probe or is_q6_probe:
                meta["runner_session_marker_created_at"] = utc_iso()
            raw_capture = RawCapture(raw_path, session_id)
            meta.update(raw_capture.receipt_fields(), capture_path=raw_path.name,
                        runner_session_marker_flushed=True)
            save()

            cpu_case_list_path = None
            if is_cpu_pipeline_probe:
                cpu_case_list_path = out / "case_list.json"
                with cpu_case_list_path.open("x", encoding="utf-8") as case_file:
                    case_file.write(json.dumps(probe_identity["case_list_spec"], indent=2, sort_keys=True) + "\n")
                    case_file.flush()
                    os.fsync(case_file.fileno())
                meta["case_list_path"] = str(cpu_case_list_path)
                meta["case_list_sha256"] = build_receipt["case_sha256"]
                meta["case_list_file_sha256"] = zhash(cpu_case_list_path)
                save()

            # Byte mode plus the exclusive, fsynced UUID header binds the listener
            # output to this invocation before any child bytes can arrive.
            meta["capture_stream_started_at"] = stamps()
            if is_tick_probe or is_q6_probe:
                meta["listener_started_at"] = utc_iso()
                meta["passive_listener"] = True
            if is_q6_probe:
                q6_capture_deadline = time.monotonic() + Q6_CAPTURE_TIMEOUT_SECONDS
                meta["capture_window_deadline_seconds"] = Q6_CAPTURE_TIMEOUT_SECONDS
            else:
                q6_capture_deadline = None
            proc = live.debug_process_bytes(port)
            q: "queue.Queue[bytes | None]" = queue.Queue()
            threading.Thread(target=reader, args=(proc, q), daemon=True).start()
            deadline = q6_capture_deadline if is_q6_probe else session_started + args.session_limit - 30
            error_token = args.done_prefix.split(",")[0] + ",ERROR"
            pending = bytearray()
            aux_idle_seen = False
            q6_start_lines: list[str] = []
            q6_done_lines: list[str] = []

            def set_terminal(value: str) -> None:
                nonlocal terminal, terminal_observed_monotonic
                if terminal is None:
                    terminal = value
                    terminal_observed_monotonic = time.monotonic()
                    meta["terminal_observed_at"] = stamps()
                    meta["terminal_elapsed_ms"] = round((time.monotonic() - session_started) * 1000, 3)

            with (out / "usb_log.txt").open("x", encoding="utf-8") as log:
                def record_lines(lines: list[str]) -> None:
                    nonlocal aux_idle_seen, rowpair_aux_idle_ready_seen, pak_ras_rowpair_aux_idle_ready_seen
                    for line in lines:
                        if "first_guest_line_received_at" not in meta:
                            meta["first_guest_line_received_at"] = stamps()
                        if is_q6_probe:
                            value = line.strip()
                            if value.startswith("T64QI,START,"):
                                q6_start_lines.append(value)
                                match = Q6_START_LINE_RE.fullmatch(value)
                                if (match is None or len(q6_start_lines) != 1 or
                                        match.group(1) != build_receipt.get("build_id")):
                                    meta.setdefault("q6_invalid_start_lines", []).append(value)
                            elif value.startswith("T64QI,DONE,"):
                                q6_done_lines.append(value)
                                done_match = Q6_DONE_LINE_RE.fullmatch(value)
                                start_match = (Q6_START_LINE_RE.fullmatch(q6_start_lines[0])
                                               if len(q6_start_lines) == 1 else None)
                                if (done_match is None or start_match is None or
                                        done_match.group(1) != build_receipt.get("build_id") or
                                        done_match.group(2) != start_match.group(2)):
                                    meta.setdefault("q6_rejected_done_lines", []).append(value)
                                    set_terminal("GUEST_DONE_REJECTED")
                                else:
                                    set_terminal("DONE")
                            elif error_token in line:
                                meta.setdefault("error_lines", []).append(line.strip())
                                meta.setdefault("guest_error_observed_at", stamps())
                                set_terminal("GUEST_ERROR")
                            elif "T64BENCH,CRASH_AUTO_REBOOT" in line:
                                meta["guest_crash_marker"] = line.strip()
                                meta["guest_crash_observed_at"] = stamps()
                                set_terminal("CRASH")
                            continue
                        if args.done_prefix in line:
                            set_terminal("DONE")
                        elif is_tick_probe and (
                                line.startswith("T64CPU,DONE,") or line.startswith("T64RSPPAIR,DONE,")):
                            meta.setdefault("guest_failed_done_lines", []).append(line.strip())
                            set_terminal("GUEST_DONE_REJECTED")
                        elif error_token in line:
                            meta.setdefault("error_lines", []).append(line.strip())
                            meta.setdefault("guest_error_observed_at", stamps())
                        elif "AUX_IDLE" in line:
                            aux_idle_seen = True
                            if ROWPAIR_AUX_IDLE in line:
                                rowpair_aux_idle_ready_seen = True
                            if PAK_RAS_ROWPAIR_AUX_IDLE in line:
                                pak_ras_rowpair_aux_idle_ready_seen = True
                            meta.setdefault("aux_idle_observed_at", stamps())
                            set_terminal("AUX_IDLE")
                        elif "T64BENCH,CRASH_AUTO_REBOOT" in line:
                            meta["guest_crash_marker"] = line.strip()
                            meta["guest_crash_observed_at"] = stamps()
                            set_terminal("CRASH")

                def record_chunk(chunk: bytes) -> bool:
                    meta.setdefault("first_payload_received_at", stamps())
                    raw_capture.write(chunk)
                    record_lines(timestamp_usb_bytes(log, pending, chunk))
                    return aux_idle_seen

                while terminal is None:
                    left = deadline - time.monotonic()
                    if left <= 0:
                        set_terminal("TIMEOUT")
                        break
                    try:
                        chunk = q.get(timeout=min(left, 1.0))
                    except queue.Empty:
                        continue
                    if chunk is None:
                        set_terminal("STREAM_CLOSED")
                        break
                    record_chunk(chunk)

                suffix_started = time.monotonic()
                meta["terminal_suffix_wait_started_at"] = stamps()
                aux_idle_seen = drain_terminal_suffix(
                    q, record_chunk, aux_idle_seen=aux_idle_seen,
                    wait_for_aux_idle=(terminal == "DONE" and not is_tick_probe and not is_q6_probe),
                )
                meta["terminal_suffix_wait_ms"] = round((time.monotonic() - suffix_started) * 1000, 3)
                record_lines(timestamp_usb_bytes(log, pending, flush_tail=True))
                meta["aux_idle_seen"] = aux_idle_seen
                meta["capture_drain_completed_at"] = stamps()
            if is_rowpair_probe:
                meta["rowpair_aux_idle_ready_seen"] = rowpair_aux_idle_ready_seen
            if is_pak_ras_rowpair_probe:
                meta["pak_ras_rowpair_aux_idle_ready_seen"] = pak_ras_rowpair_aux_idle_ready_seen
            if is_q6_probe:
                meta["q6_start_lines"] = q6_start_lines
                meta["q6_done_lines"] = q6_done_lines
                if terminal == "DONE" and (len(q6_start_lines) != 1 or len(q6_done_lines) != 1):
                    terminal = "GUEST_DONE_REJECTED"
                    meta["q6_terminal_error"] = "expected exactly one matching START and DONE line"
            meta["terminal"] = terminal
            capture_log = out / "usb_log.txt"
            if is_supported_probe:
                meta["capture_log"] = {"path": capture_log.name, "sha256": zhash(capture_log),
                                       "bytes": capture_log.stat().st_size}
                live.terminate_child(proc)
                proc = None
                raw_capture.close()
                meta.update(raw_capture.receipt_fields())
                meta["raw_capture_closed_at"] = stamps()
                if terminal_observed_monotonic is not None:
                    meta["terminal_to_raw_capture_close_ms"] = round(
                        (time.monotonic() - terminal_observed_monotonic) * 1000, 3
                    )
                save()
                if is_q6_probe:
                    meta["physical_run_performed"] = terminal == "DONE"
                    meta["finished_utc"] = utc_iso()
                    if terminal == "DONE":
                        meta["q6_readback_started_at"] = stamps()
                        meta["q6_readbacks"] = _q6_readbacks(port, rom, out)
                        meta["q6_readback_completed_at"] = stamps()
                        meta["status"] = "captured" if meta["q6_readbacks"]["status"] == "passed" else "failed"
                    else:
                        meta["q6_readbacks"] = {"status": "skipped", "reason": "no exact successful DONE line"}
                        meta["status"] = "failed"
                    save()
                else:
                    # Read back after capture so the transfer proof does not overlap
                    # or perturb the measured ROM run.
                    meta["rom_readback_started_at"] = stamps()
                    readback_path = out / "uploaded_rom_readback.z64"
                    readback_log = out / "readback.log"
                    readback_cp = live.deployer_cmd(
                        port,
                        ["dump", "0x00000000", hex(rom.stat().st_size), str(readback_path)],
                        timeout=120,
                    )
                    readback_log.write_text(readback_cp.stdout + readback_cp.stderr, encoding="utf-8")
                    readback_exists = readback_path.is_file()
                    readback_bytes = readback_path.stat().st_size if readback_exists else 0
                    readback_sha = zhash(readback_path) if readback_exists else ""
                    readback_ok = (readback_cp.returncode == 0 and readback_exists and
                                   readback_bytes == rom.stat().st_size and readback_sha == digest)
                    meta["upload_readback"] = {
                        "returncode": readback_cp.returncode,
                        "status": "passed" if readback_ok else "failed",
                        "address": ROM_SDRAM_ADDRESS,
                        "path": readback_path.name,
                        "sha256": readback_sha,
                        "bytes": readback_bytes,
                        "log_path": readback_log.name,
                        "log_sha256": zhash(readback_log),
                        "log_bytes": readback_log.stat().st_size,
                    }
                    if is_tick_probe or is_timing_ladder_probe:
                        meta.update(readback_sha256=readback_sha,
                                    byte_for_byte_match=readback_ok,
                                    readback_size_bytes=readback_bytes)
                    meta["rom_readback_completed_at"] = stamps()
                    if terminal_observed_monotonic is not None:
                        meta["terminal_to_readback_complete_ms"] = round(
                            (time.monotonic() - terminal_observed_monotonic) * 1000, 3
                        )
                    save()
                    if not readback_ok and not is_tick_probe:
                        raise RuntimeError("SC64 ROM readback differs from the final local image; see readback.log")

                    meta["physical_run_performed"] = terminal == "DONE"
                    if is_tick_probe:
                        meta["status"] = "complete" if terminal == "DONE" and readback_ok else "failed"
                        meta["finished_utc"] = utc_iso()
                    else:
                        meta["status"] = "captured" if terminal in ("DONE", "AUX_IDLE") else "failed"
            else:
                meta["status"] = "captured" if terminal in ("DONE", "AUX_IDLE") else "failed"
            if args.done_prefix == "T64RAS,DONE":
                meta["strict_verification_started_at"] = stamps()
                save()
                strict = verify_ras_run_artifacts(
                    capture_log, raw_path, out / "run_meta.json",
                    expected_build_id=build_receipt.get("build_id")
                )
                strict_tmp = out / "strict.json.tmp"
                strict_tmp.write_text(json.dumps(strict, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                strict_tmp.replace(out / "strict.json")
                meta["strict_verification_completed_at"] = stamps()
                if terminal_observed_monotonic is not None:
                    meta["terminal_to_strict_complete_ms"] = round(
                        (time.monotonic() - terminal_observed_monotonic) * 1000, 3
                    )
                meta["strict_report"] = "strict.json"
                meta["strict_passed"] = strict["passed"]
                if not strict["passed"]:
                    meta["status"] = "failed"
            elif is_timing_ladder_probe:
                meta["strict_verification_started_at"] = stamps()
                save()
                strict_path = out / "strict.json"
                binding = validate_runner_capture_binding(raw_path, meta)
                raw_bytes = raw_path.read_bytes()
                expected_header = RUNNER_SESSION_HEADER_PREFIX + str(meta.get("runner_session_id", "")).encode("ascii")
                header, separator, guest_bytes = raw_bytes.partition(b"\n")
                marker_matches = bool(separator and header == expected_header)
                payload_path = out / "usb_guest_raw.txt"
                with payload_path.open("xb") as guest_file:
                    guest_file.write(guest_bytes if separator else b"")
                    guest_file.flush()
                    os.fsync(guest_file.fileno())
                verifier = ROOT / "scripts/verify_rdram_timing_ladder.py"
                profile = build_receipt.get("configuration", {}).get("profile", "")
                verify_cp = subprocess.run(
                    [sys.executable, str(verifier), "--capture", str(payload_path),
                     "--profile", profile, "--output", str(out / "strict_payload.json")],
                    cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                )
                try:
                    strict = _read_json_object(out / "strict_payload.json", "timing-ladder strict payload")
                except StockPreflightError:
                    strict = {"passed": False, "errors": [verify_cp.stdout.strip() or
                                                              "timing-ladder verifier returned no report"]}
                strict_errors = strict.setdefault("errors", [])
                if not binding["passed"]:
                    strict_errors.extend(binding["errors"])
                if not marker_matches:
                    strict_errors.append("runner UUID marker does not match the extracted guest payload")
                if terminal != "DONE":
                    strict_errors.append("canonical timing-ladder DONE terminal marker was not observed")
                if not meta.get("byte_for_byte_match"):
                    strict_errors.append("uploaded ROM readback did not match the local candidate image")
                strict["capture_binding"] = binding
                strict["uuid_marker_matches"] = marker_matches
                strict["rom_readback_passed"] = meta.get("byte_for_byte_match") is True
                strict["verifier_returncode"] = verify_cp.returncode
                strict["verifier_output"] = verify_cp.stdout.strip()
                strict["passed"] = bool(
                    strict.get("passed") is True and verify_cp.returncode == 0 and binding["passed"] and
                    marker_matches and terminal == "DONE" and meta.get("byte_for_byte_match") is True
                )
                strict_path.write_text(json.dumps(strict, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                meta["strict_verification_completed_at"] = stamps()
                meta["strict_report"] = strict_path.name
                meta["guest_payload_path"] = payload_path.name
                meta["strict_passed"] = strict["passed"]
                if not strict["passed"]:
                    meta["status"] = "failed"
            elif is_geometry_probe and terminal == "DONE":
                meta["strict_verification_started_at"] = stamps()
                save()
                strict_path = out / "strict.json"
                binding = validate_runner_capture_binding(raw_path, meta)
                raw_payload_path = out / "usb_guest_raw.txt"
                raw_bytes = raw_path.read_bytes()
                _, separator, guest_bytes = raw_bytes.partition(b"\n")
                if separator:
                    raw_payload_path.write_bytes(guest_bytes)
                verifier = ROOT / "benchmarks/n64/rdram_geometry_probe/verify_capture.py"
                verify_cp = subprocess.run(
                    [sys.executable, str(verifier), "--log", str(raw_payload_path),
                     "--receipt", str(build_receipt_path), "--output", str(strict_path)],
                    cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                )
                if verify_cp.returncode and not strict_path.exists():
                    strict_path.write_text(json.dumps({"passed": False, "error": verify_cp.stdout},
                                                      indent=2, sort_keys=True) + "\n", encoding="utf-8")
                strict = _read_json_object(strict_path, "geometry strict report")
                strict["capture_binding"] = binding
                strict["passed"] = bool(verify_cp.returncode == 0 and binding["passed"] and separator)
                if verify_cp.returncode and "error" not in strict:
                    strict["error"] = verify_cp.stdout
                if not binding["passed"]:
                    strict.setdefault("errors", []).extend(binding["errors"])
                if not separator:
                    strict.setdefault("errors", []).append("raw capture is missing its runner header separator")
                strict_path.write_text(json.dumps(strict, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                meta["strict_verification_completed_at"] = stamps()
                meta["strict_report"] = strict_path.name
                meta["strict_passed"] = strict["passed"]
                if not strict["passed"]:
                    meta["status"] = "failed"
            elif is_pak_ras_rowpair_probe:
                meta["strict_verification_started_at"] = stamps()
                save()
                strict_path = out / "strict.json"
                binding = validate_runner_capture_binding(raw_path, meta)
                raw_bytes = raw_path.read_bytes()
                expected_marker = RUNNER_SESSION_HEADER_PREFIX + str(meta.get("runner_session_id", "")).encode("ascii")
                header, separator, guest_bytes = raw_bytes.partition(b"\n")
                marker_matches = bool(separator and header == expected_marker)
                raw_payload_path = out / "usb_guest_raw.txt"
                raw_payload_path.write_bytes(guest_bytes if separator else b"")
                verifier = ROOT / "benchmarks/n64/rdram_pak_ras_rowpair_probe/verify_capture.py"
                verify_cp = subprocess.run(
                    [sys.executable, str(verifier), "--log", str(raw_payload_path),
                     "--rom", str(rom), "--case-list", str(build_receipt["case_list_path"]),
                     "--build-receipt", str(build_receipt_path),
                     "--preregistration", str(build_receipt["preregistration_path"]),
                     "--output", str(strict_path)],
                    cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                )
                try:
                    strict = _read_json_object(strict_path, "Pak RAS row-pair strict report")
                except StockPreflightError:
                    strict = {"passed": False, "errors": [verify_cp.stdout.strip() or
                                                              "Pak RAS row-pair verifier returned no report"]}
                strict_errors = strict.setdefault("errors", [])
                if not binding["passed"]:
                    strict_errors.extend(binding["errors"])
                if not marker_matches:
                    strict_errors.append("raw capture UUID marker does not match the extracted guest payload")
                if terminal != "DONE":
                    strict_errors.append("canonical Pak RAS row-pair DONE marker was not observed")
                if not pak_ras_rowpair_aux_idle_ready_seen:
                    strict_errors.append("canonical Pak RAS row-pair AUX_IDLE,ready=1 marker was not observed")
                if meta.get("upload_readback", {}).get("status") != "passed":
                    strict_errors.append("uploaded ROM readback differs from the local ROM")
                strict["capture_binding"] = binding
                strict["uuid_marker_matches"] = marker_matches
                strict["rom_readback_passed"] = meta.get("upload_readback", {}).get("status") == "passed"
                strict["verifier_returncode"] = verify_cp.returncode
                strict["verifier_output"] = verify_cp.stdout.strip()
                strict["passed"] = bool(
                    strict.get("schema") == "t64_rdram_pak_ras_rowpair_summary_v1" and
                    verify_cp.returncode == 0 and binding["passed"] and marker_matches and
                    terminal == "DONE" and pak_ras_rowpair_aux_idle_ready_seen and
                    strict["rom_readback_passed"]
                )
                strict_path.write_text(json.dumps(strict, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                meta["strict_verification_completed_at"] = stamps()
                meta["strict_report"] = strict_path.name
                meta["guest_payload_path"] = raw_payload_path.name
                meta["strict_passed"] = strict["passed"]
                meta["physical_run_performed"] = bool(terminal == "DONE" and pak_ras_rowpair_aux_idle_ready_seen)
                if not strict["passed"]:
                    meta["status"] = "failed"
            elif is_rowpair_probe:
                meta["strict_verification_started_at"] = stamps()
                save()
                strict_path = out / "strict.json"
                binding = validate_runner_capture_binding(raw_path, meta)
                raw_bytes = raw_path.read_bytes()
                expected_marker = RUNNER_SESSION_HEADER_PREFIX + str(meta.get("runner_session_id", "")).encode("ascii")
                header, separator, guest_bytes = raw_bytes.partition(b"\n")
                marker_matches = bool(separator and header == expected_marker)
                raw_payload_path = out / "usb_guest_raw.txt"
                raw_payload_path.write_bytes(guest_bytes if separator else b"")
                verifier = ROOT / "benchmarks/n64/rdram_rowpair_probe/verify_capture.py"
                verify_cp = subprocess.run(
                    [sys.executable, str(verifier), "--log", str(raw_payload_path),
                     "--case-list", str(build_receipt["case_list_path"]),
                     "--build-receipt", str(build_receipt_path)],
                    cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                )
                try:
                    strict = json.loads(verify_cp.stdout)
                    if not isinstance(strict, dict):
                        raise json.JSONDecodeError("verifier output is not an object", verify_cp.stdout, 0)
                except json.JSONDecodeError:
                    strict = {"error": verify_cp.stdout.strip() or "row-pair verifier returned no JSON object"}
                strict["capture_binding"] = binding
                strict["uuid_marker_matches"] = marker_matches
                strict["verifier_returncode"] = verify_cp.returncode
                strict_errors = strict.setdefault("errors", [])
                if not binding["passed"]:
                    strict_errors.extend(binding["errors"])
                if not marker_matches:
                    strict_errors.append("raw capture UUID marker does not match the extracted guest payload")
                if terminal != "DONE":
                    strict_errors.append("canonical row-pair DONE terminal marker was not observed")
                if not rowpair_aux_idle_ready_seen:
                    strict_errors.append("canonical row-pair AUX_IDLE,ready=1 marker was not observed")
                strict["passed"] = bool(
                    verify_cp.returncode == 0 and binding["passed"] and marker_matches and
                    terminal == "DONE" and rowpair_aux_idle_ready_seen
                )
                strict_path.write_text(json.dumps(strict, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                meta["strict_verification_completed_at"] = stamps()
                meta["strict_report"] = strict_path.name
                meta["guest_payload_path"] = raw_payload_path.name
                meta["strict_passed"] = strict["passed"]
                meta["physical_run_performed"] = bool(terminal == "DONE" and rowpair_aux_idle_ready_seen)
                if not strict["passed"]:
                    meta["status"] = "failed"
            elif is_cpu_pipeline_probe:
                meta["strict_verification_started_at"] = stamps()
                save()
                strict_path = out / "strict.json"
                binding = validate_runner_capture_binding(raw_path, meta)
                raw_bytes = raw_path.read_bytes()
                expected_header = RUNNER_SESSION_HEADER_PREFIX + str(meta.get("runner_session_id", "")).encode("ascii")
                header, separator, guest_bytes = raw_bytes.partition(b"\n")
                marker_matches = bool(separator and header == expected_header)
                payload_path = out / "usb_guest_raw.txt"
                with payload_path.open("xb") as guest_file:
                    guest_file.write(guest_bytes if separator else b"")
                    guest_file.flush()
                    os.fsync(guest_file.fileno())
                verifier = ROOT / "benchmarks/n64/cpu_pipeline_ident_probe/verify_capture.py"
                # Validate the extracted guest transcript, then use the verifier's separate
                # UUID-prefixed raw-capture mode to bind it to this runner receipt.
                payload_strict_path = out / "strict_payload.json"
                payload_verify_cp = subprocess.run(
                    [sys.executable, str(verifier), "--capture", str(payload_path),
                     "--case-list", str(cpu_case_list_path),
                     "--build-receipt", str(build_receipt_path), "--rom", str(rom),
                     "--output", str(payload_strict_path)],
                    cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                )
                verify_cp = subprocess.run(
                    [sys.executable, str(verifier), "--capture", str(raw_path),
                     "--case-list", str(cpu_case_list_path),
                     "--build-receipt", str(build_receipt_path), "--rom", str(rom),
                     "--runner-receipt", str(out / "run_meta.json"), "--output", str(strict_path)],
                    cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                )
                try:
                    strict = _read_json_object(strict_path, "CPU pipeline strict report")
                except StockPreflightError:
                    strict = {"evidence": "FAILED / UNCLEAN", "errors": [
                        verify_cp.stdout.strip() or "CPU pipeline verifier returned no report"
                    ]}
                strict_errors = strict.setdefault("errors", [])
                if not binding["passed"]:
                    strict_errors.extend(binding["errors"])
                if not marker_matches:
                    strict_errors.append("raw capture UUID marker does not match the extracted guest payload")
                if terminal != "DONE":
                    strict_errors.append("canonical CPU pipeline DONE terminal marker was not observed")
                if not meta.get("byte_for_byte_match"):
                    strict_errors.append("uploaded ROM readback did not match the exact local image")
                strict["capture_binding"] = binding
                strict["uuid_marker_matches"] = marker_matches
                strict["payload_verification"] = {
                    "path": payload_strict_path.name,
                    "returncode": payload_verify_cp.returncode,
                    "output": payload_verify_cp.stdout.strip(),
                    "passed": payload_verify_cp.returncode == 0 and payload_strict_path.is_file(),
                }
                strict["verifier_returncode"] = verify_cp.returncode
                strict["verifier_output"] = verify_cp.stdout.strip()
                if payload_verify_cp.returncode:
                    strict_errors.append("strict verifier rejected the extracted guest payload")
                strict["passed"] = bool(
                    payload_verify_cp.returncode == 0 and payload_strict_path.is_file() and
                    verify_cp.returncode == 0 and
                    binding["passed"] and marker_matches and
                    terminal == "DONE" and meta.get("byte_for_byte_match") is True
                )
                strict_path.write_text(json.dumps(strict, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                meta["strict_verification_completed_at"] = stamps()
                meta["strict_report"] = strict_path.name
                meta["guest_payload_path"] = payload_path.name
                meta["strict_passed"] = strict["passed"]
                if not strict["passed"]:
                    meta["status"] = "failed"
            elif is_rsp_pairing_probe:
                meta["strict_verification_started_at"] = stamps()
                save()
                strict_path = out / "strict.json"
                binding = validate_runner_capture_binding(raw_path, meta)
                raw_bytes = raw_path.read_bytes()
                expected_header = RUNNER_SESSION_HEADER_PREFIX + str(meta.get("runner_session_id", "")).encode("ascii")
                header, separator, guest_bytes = raw_bytes.partition(b"\n")
                marker_matches = bool(separator and header == expected_header)
                payload_path = out / "usb_guest_raw.txt"
                with payload_path.open("xb") as guest_file:
                    guest_file.write(guest_bytes if separator else b"")
                    guest_file.flush()
                    os.fsync(guest_file.fileno())
                verifier = ROOT / "benchmarks/n64/rsp_pairing_ident_probe/verify_capture.py"
                verify_cp = subprocess.run(
                    [sys.executable, str(verifier), "--log", str(payload_path),
                     "--case-list", str(build_receipt["case_list_path"]),
                     "--build-receipt", str(build_receipt_path)],
                    cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                )
                try:
                    verified = json.loads(verify_cp.stdout)
                    if not isinstance(verified, dict):
                        raise json.JSONDecodeError("verifier output is not an object", verify_cp.stdout, 0)
                except json.JSONDecodeError:
                    verified = {"error": verify_cp.stdout.strip() or "RSP pairing verifier returned no JSON object"}
                strict_errors = []
                if not binding["passed"]:
                    strict_errors.extend(binding["errors"])
                if not marker_matches:
                    strict_errors.append("raw capture UUID marker does not match the extracted guest payload")
                if terminal != "DONE":
                    strict_errors.append("canonical RSP pairing DONE terminal marker was not observed")
                if not meta.get("byte_for_byte_match"):
                    strict_errors.append("uploaded ROM readback did not match the exact local image")
                verifier_complete = (verify_cp.returncode == 0 and verified.get("sample_rows") == 2156 and
                                     verified.get("evidence_class") == "HOST")
                strict = {
                    "schema": "t64_rsp_pairing_runner_verification_v1",
                    "passed": bool(verifier_complete and binding["passed"] and marker_matches and
                                   terminal == "DONE" and meta.get("byte_for_byte_match") is True),
                    "evidence_class": "HOST verifier plus runner-bound capture; UNCLEAN",
                    "runtime_provenance": "bound to this runner session only; no timing calibration or independent review",
                    "capture_binding": binding,
                    "uuid_marker_matches": marker_matches,
                    "rom_readback_passed": meta.get("byte_for_byte_match") is True,
                    "verifier_returncode": verify_cp.returncode,
                    "verifier_result": verified,
                    "errors": strict_errors,
                }
                strict_path.write_text(json.dumps(strict, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                meta["strict_verification_completed_at"] = stamps()
                meta["strict_report"] = strict_path.name
                meta["guest_payload_path"] = payload_path.name
                meta["strict_passed"] = strict["passed"]
                meta["verifier_sample_rows"] = verified.get("sample_rows")
                if not strict["passed"]:
                    meta["status"] = "failed"
        except BaseException as exc:
            meta.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            try:
                live.terminate_child(proc)
            finally:
                if raw_capture is not None:
                    raw_capture.close()
                    meta.update(raw_capture.receipt_fields())
                teardown_started_monotonic = time.monotonic()
                meta["teardown_started_at"] = stamps()
                meta["end"] = stamps()
                meta["locked_session_seconds"] = time.monotonic() - session_started
                meta["teardown"] = "AUX reboot on sc64_session exit"
                save()
    meta["teardown_completed_at"] = stamps()
    if teardown_started_monotonic is not None:
        meta["teardown_seconds"] = round(time.monotonic() - teardown_started_monotonic, 3)
    if session_started is not None:
        meta["locked_session_seconds"] = time.monotonic() - session_started
    meta["end"] = meta["teardown_completed_at"]
    if is_q6_probe:
        meta["teardown_completed_utc"] = utc_iso()
        teardown = meta.get("teardown")
        park_ok = (isinstance(teardown, dict) and
                   teardown.get("mode") == "park_rom_readback_verified" and
                   (out / "park_rom_readback.z64").is_file())
        if terminal == "DONE":
            run_receipt = _q6_run_receipt(out, meta, build_receipt, build_receipt_path,
                                          probe_identity, args, decoded_reuse=receipt_identifies_q6_reuse)
            strict_path = out / "strict.json"
            meta["strict_verification_started_at"] = stamps()
            save()
            verifier = (ROOT / "benchmarks/n64/q6_integrated_probe/verify_decoded_reuse_capture.py"
                        if receipt_identifies_q6_reuse else
                        ROOT / "benchmarks/n64/q6_integrated_probe/verify_capture.py")
            verify_cp = subprocess.run(
                [sys.executable, str(verifier), str(out / "capture.bin"),
                 "--run", str(out / "run.json"), "--build", str(build_receipt_path),
                 "--output", str(out / "verified-host.json")],
                cwd=ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            )
            strict = {"schema": "tensor64.q6-integrated-runner-verification.v1",
                      "passed": verify_cp.returncode == 0 and park_ok,
                      "verifier_returncode": verify_cp.returncode,
                      "verifier_output": verify_cp.stdout.strip(),
                      "park_rom_readback_verified": park_ok,
                      "terminal": terminal,
                      "q6_readbacks": meta.get("q6_readbacks", {})}
            if not park_ok:
                strict.setdefault("errors", []).append("park ROM readback did not match the pinned digest")
            if verify_cp.returncode != 0 and not verify_cp.stdout.strip():
                strict.setdefault("errors", []).append("Q6 verifier returned nonzero without diagnostics")
            strict_path.write_text(json.dumps(strict, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            meta["strict_verification_completed_at"] = stamps()
            meta["strict_report"] = strict_path.name
            meta["strict_passed"] = strict["passed"]
            meta["status"] = "complete" if strict["passed"] else "failed"
        else:
            meta["strict_passed"] = False
            meta["status"] = "failed"
            meta["q6_terminal_error"] = meta.get("q6_terminal_error", "no exact successful DONE line")
    if is_tick_probe:
        meta["teardown_completed_utc"] = utc_iso()
        teardown = meta.get("teardown")
        if not isinstance(teardown, dict) or teardown.get("mode") != "park_rom_uploaded":
            meta["status"] = "failed"
            meta["teardown_failure"] = "park ROM teardown was not confirmed"
            strict_path = out / "strict.json"
            if strict_path.is_file():
                strict = _read_json_object(strict_path, "Tick strict report")
                strict["passed"] = False
                strict.setdefault("errors", []).append("normal park-ROM teardown was not confirmed")
                strict_path.write_text(json.dumps(strict, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                meta["strict_passed"] = False
    save()
    if meta["status"] == "captured":
        return 0
    if is_tick_probe and meta["status"] == "complete" and meta.get("strict_passed") is True:
        return 0
    if is_q6_probe and meta["status"] == "complete" and meta.get("strict_passed") is True:
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
