#!/usr/bin/env python3
"""Capture a reproducible Tensor64 physical-N64 / SummerCart64 run bundle."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import pathlib
import re
import shlex
import shutil
import struct
import subprocess
import sys
import zlib

from sc64_capture_status import (classify_extractor, classify_raw_sram,
                                 extraction_is_validated,
                                 rom_build_ids_from_bytes,
                                 rom_build_ids_from_telemetry,
                                 rom_telemetry_association)
from sc64_lock import SC64LockError, acquire_sc64_lock, release_sc64_lock


ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_DEPLOYER = ROOT / "dist/summercart64_payload/host-tools/sc64deployer"
DEFAULT_EXTRACTOR = ROOT / "benchmarks/n64/extract_hardware_telemetry.py"
DEFAULT_OUTPUT = ROOT / "benchmarks/n64/results/physical-sc64"
CRASH1_MAGIC = b"T64CRSH1"
CRASH2_MAGIC = b"T64CRSH2"
SRAM_BYTES = 32768
LIVE_BYTES = 64
CRASH2_BYTES = 608
CRASH2_OFFSET = SRAM_BYTES - LIVE_BYTES - CRASH2_BYTES


def run(cmd: list[str], *, check: bool = False) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True, check=check)


def repo_guard() -> None:
    cp = run([str(ROOT / "scripts/check_upstream_main_only.sh")])
    if cp.returncode:
        raise RuntimeError(
            "repository main-only guard failed:\n" + cp.stdout + cp.stderr
        )


def resolve_command_path(path: pathlib.Path) -> pathlib.Path:
    """Resolve command paths with the same base directory used by run()."""
    expanded = path.expanduser()
    return expanded.resolve() if expanded.is_absolute() else (ROOT / expanded).resolve()


def is_repo_path(path: pathlib.Path) -> bool:
    try:
        path.expanduser().resolve().relative_to(ROOT)
        return True
    except ValueError:
        return False


def preflight_capture_tools(
    deployer: pathlib.Path, extractor: pathlib.Path
) -> tuple[pathlib.Path, pathlib.Path]:
    """Resolve and validate capture tools before an evidence directory exists."""
    resolved_deployer = resolve_command_path(deployer)
    resolved_extractor = resolve_command_path(extractor)

    guard_repo_path(resolved_deployer)
    if not resolved_deployer.is_file():
        raise RuntimeError(f"SC64 deployer is not a regular file: {resolved_deployer}")
    if not os.access(resolved_deployer, os.X_OK):
        raise RuntimeError(f"SC64 deployer is not executable: {resolved_deployer}")

    guard_repo_path(resolved_extractor)
    if not resolved_extractor.is_file():
        raise RuntimeError(f"telemetry extractor is not a regular file: {resolved_extractor}")
    if not os.access(resolved_extractor, os.R_OK):
        raise RuntimeError(f"telemetry extractor is not readable: {resolved_extractor}")

    return resolved_deployer, resolved_extractor


def guard_repo_path(path: pathlib.Path) -> None:
    if is_repo_path(path):
        repo_guard()


def repo_run(cmd: list[str], *, repo_op: bool = True) -> subprocess.CompletedProcess[str]:
    if repo_op:
        repo_guard()
    return run(cmd)


def sha256(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def retain_artifact(kind: str, candidate: pathlib.Path,
                    output_dir: pathlib.Path) -> dict[str, object]:
    """Copy a supplied ROM/ELF into the capture bundle and record both paths."""
    source = candidate.expanduser().resolve()
    guard_repo_path(source)
    exists = source.exists()
    record: dict[str, object] = {
        "path": str(source),
        "exists": exists,
        "size": None,
        "sha256": None,
        "retained_path": None,
        "retained_size": None,
        "retained_sha256": None,
    }
    if not exists:
        return record

    guard_repo_path(source)
    if not source.is_file():
        record["error"] = "not_a_regular_file"
        return record

    guard_repo_path(source)
    size = source.stat().st_size
    guard_repo_path(source)
    digest = sha256(source)
    retained_name = f"{kind}{source.suffix.lower()}"
    retained = output_dir / retained_name
    guard_repo_path(retained)
    shutil.copy2(source, retained)
    guard_repo_path(retained)
    retained_size = retained.stat().st_size
    guard_repo_path(retained)
    retained_digest = sha256(retained)
    if retained_size != size or retained_digest != digest:
        raise RuntimeError(f"retained {kind} copy failed size/hash verification")

    record.update({
        "size": size,
        "sha256": digest,
        "retained_path": retained.name,
        "retained_size": retained_size,
        "retained_sha256": retained_digest,
    })
    return record


def write_process(path: pathlib.Path, cp: subprocess.CompletedProcess[str]) -> None:
    guard_repo_path(path)
    path.write_text(
        f"$ {shlex.join(cp.args)}\n"
        f"exit={cp.returncode}\n\n"
        f"--- stdout ---\n{cp.stdout}"
        f"\n--- stderr ---\n{cp.stderr}",
        encoding="utf-8",
    )


def parse_crash_epc(image: bytes) -> int | None:
    if len(image) != SRAM_BYTES:
        return None

    crash2 = image[CRASH2_OFFSET:CRASH2_OFFSET + CRASH2_BYTES]
    if crash2[:8] == CRASH2_MAGIC:
        version = struct.unpack_from(">I", crash2, 8)[0]
        reg_bytes = struct.unpack_from(">I", crash2, 56)[0]
        expected_crc = struct.unpack_from(">I", crash2, 604)[0]
        actual_crc = zlib.crc32(crash2[:604]) & 0xFFFFFFFF
        if version == 2 and reg_bytes == 544 and expected_crc == actual_crc:
            # reg_block_t: 32x u64 GPR, HI/LO, SR, CR, EPC, FC31.
            return struct.unpack_from(">I", crash2, 60 + 280)[0]

    crash1 = image[-LIVE_BYTES:]
    if crash1[:8] != CRASH1_MAGIC:
        return None
    values = struct.unpack(">14I", crash1[8:64])
    if values[13] != (zlib.crc32(crash1[:60]) & 0xFFFFFFFF):
        return None
    return values[2]


def sanitize_label(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9._-]+", "-", value.strip()).strip("-")
    return value or "capture"


def failure_manifest_record(stage: str, exc: BaseException) -> dict[str, object]:
    return {
        "capture_state": "incomplete",
        "failure_stage": stage,
        "error_type": type(exc).__name__,
        "error": str(exc),
    }


def write_failure_manifest(
    output_dir: pathlib.Path, stage: str, exc: BaseException
) -> None:
    """Best-effort durable marker for a bundle interrupted by an exception."""
    path = output_dir / "capture-failure.json"
    try:
        guard_repo_path(path)
        record = failure_manifest_record(stage, exc)
        record["recorded_at"] = dt.datetime.now().astimezone().isoformat()
        path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    except Exception as manifest_exc:
        sys.stderr.write(
            f"warning: could not write capture failure manifest: {manifest_exc}\n"
        )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--label", default="capture")
    ap.add_argument("--output-root", type=pathlib.Path, default=DEFAULT_OUTPUT)
    ap.add_argument("--deployer", type=pathlib.Path, default=DEFAULT_DEPLOYER)
    ap.add_argument("--extractor", type=pathlib.Path, default=DEFAULT_EXTRACTOR)
    ap.add_argument("--rom", type=pathlib.Path)
    ap.add_argument("--elf", type=pathlib.Path)
    ap.add_argument("--build-flags", default="")
    ap.add_argument("--console-revision", default="")
    ap.add_argument("--expansion-pak", default="")
    ap.add_argument("--power-source", default="")
    ap.add_argument("--notes", default="")
    args = ap.parse_args()

    # This script records repository provenance and therefore honors the same
    # main-only guard used by the physical-development workflow.
    try:
        repo_guard()
        deployer, extractor = preflight_capture_tools(args.deployer, args.extractor)
        sc64_lock = acquire_sc64_lock("capture")
    except (RuntimeError, SC64LockError) as exc:
        sys.stderr.write(str(exc) + "\n")
        return 97

    stamp = dt.datetime.now().astimezone().strftime("%Y%m%d-%H%M%S-%z")
    out = args.output_root / f"{stamp}-{sanitize_label(args.label)}"
    guard_repo_path(out)
    out.mkdir(parents=True, exist_ok=False)

    try:
        failure_stage = "environment-provenance"
        commands: dict[str, subprocess.CompletedProcess[str]] = {}
        deployer_repo = is_repo_path(deployer)
        commands["sc64-list"] = repo_run(
            [str(deployer), "list"], repo_op=deployer_repo)
        commands["sc64-info-before"] = repo_run(
            [str(deployer), "info"], repo_op=deployer_repo)
        commands["sc64deployer-version"] = repo_run(
            [str(deployer), "--version"], repo_op=deployer_repo)
        commands["git-head"] = repo_run(["git", "rev-parse", "HEAD"])
        commands["git-status"] = repo_run(["git", "status", "--porcelain=v1", "--branch"])
        commands["git-diff-stat"] = repo_run(["git", "diff", "--stat"])
        commands["host-sw-vers"] = run(["sw_vers"])
        commands["host-uname"] = run(["uname", "-a"])

        for name, cp in commands.items():
            write_process(out / f"{name}.txt", cp)

        failure_stage = "download-save"
        raw = out / "telemetry.sav"
        download = repo_run(
            [str(deployer), "download", "save", str(raw)],
            repo_op=deployer_repo or is_repo_path(raw),
        )
        write_process(out / "sc64-download-save.txt", download)

        failure_stage = "extract-telemetry"
        extract = None
        telemetry = out / "telemetry.txt"
        guard_repo_path(raw)
        if download.returncode == 0 and raw.exists():
            extract = repo_run([
                sys.executable,
                str(extractor),
                str(raw),
                "--allow-partial",
                "-o",
                str(telemetry),
            ], repo_op=is_repo_path(extractor) or is_repo_path(raw)
                or is_repo_path(telemetry))
            write_process(out / "extractor.txt", extract)

        failure_stage = "post-capture-info"
        info_after = repo_run(
            [str(deployer), "info"], repo_op=deployer_repo)
        write_process(out / "sc64-info-after.txt", info_after)

        failure_stage = "retain-artifacts"
        artifacts: dict[str, dict[str, object]] = {}
        for kind, candidate in (("rom", args.rom), ("elf", args.elf)):
            if candidate:
                artifacts[kind] = retain_artifact(kind, candidate, out)

        failure_stage = "crash-symbolization"
        symbolization: dict[str, object] | None = None
        guard_repo_path(raw)
        if raw.exists():
            guard_repo_path(raw)
            image = raw.read_bytes()
            epc = parse_crash_epc(image)
            if epc is not None:
                symbolization = {"epc": f"0x{epc:08x}"}
                elf = args.elf.expanduser().resolve() if args.elf else None
                tool = shutil.which("mips64-elf-addr2line")
                if tool is None:
                    n64_inst = os.environ.get("N64_INST")
                    if n64_inst:
                        candidate = pathlib.Path(n64_inst) / "bin/mips64-elf-addr2line"
                        if candidate.exists():
                            tool = str(candidate)
                elf_exists = False
                if elf:
                    guard_repo_path(elf)
                    elf_exists = elf.exists()
                if elf and elf_exists and tool:
                    cp = repo_run(
                        [tool, "-e", str(elf), "-f", "-C", "-i", f"0x{epc:08x}"],
                        repo_op=is_repo_path(elf),
                    )
                    write_process(out / "crash-symbolization.txt", cp)
                    symbolization["exit"] = cp.returncode
                    symbolization["text"] = cp.stdout.strip()

        guard_repo_path(raw)
        raw_exists = raw.exists()
        raw_size = None
        raw_digest = None
        if raw_exists:
            guard_repo_path(raw)
            raw_size = raw.stat().st_size
            guard_repo_path(raw)
            raw_digest = sha256(raw)
        guard_repo_path(telemetry)
        telemetry_exists = telemetry.exists()
        raw_validation = classify_raw_sram(raw_size)
        extraction_validation = classify_extractor(
            extract.returncode if extract else None,
            extract.stderr if extract else "",
        )
        environment_files = [
            f"{name}.txt" for name in (
                "sc64-list",
                "sc64-info-before",
                "sc64deployer-version",
                "git-head",
                "git-status",
                "git-diff-stat",
                "host-sw-vers",
                "host-uname",
                "sc64-info-after",
            )
            if (out / f"{name}.txt").exists()
        ]
        payload_files = [
            name for name in (
                raw.name if raw_exists else None,
                telemetry.name if telemetry_exists else None,
                "sc64-download-save.txt",
                "extractor.txt" if extract is not None else None,
                "crash-symbolization.txt" if symbolization is not None else None,
            )
            if name is not None and (out / name).exists()
        ]
        git_head_ok = commands["git-head"].returncode == 0
        git_status_ok = commands["git-status"].returncode == 0

        rom_build_ids: set[str] = set()
        if "rom" in artifacts:
            retained = artifacts["rom"].get("retained_path")
            if isinstance(retained, str):
                retained_rom = out / retained
                guard_repo_path(retained_rom)
                if retained_rom.exists():
                    rom_build_ids = rom_build_ids_from_bytes(
                        retained_rom.read_bytes()
                    )
        telemetry_build_ids: set[str] = set()
        if telemetry_exists:
            guard_repo_path(telemetry)
            telemetry_build_ids = rom_build_ids_from_telemetry(
                telemetry.read_text(encoding="utf-8", errors="replace")
            )
        rom_association = rom_telemetry_association(
            "rom" in artifacts,
            rom_build_ids=rom_build_ids,
            telemetry_build_ids=telemetry_build_ids,
        )

        failure_stage = "finalize-metadata"
        capture_state = "incomplete" if download.returncode != 0 else "archived"
        metadata = {
            "captured_at": dt.datetime.now().astimezone().isoformat(),
            "capture_state": capture_state,
            "failure_stage": "download-save" if download.returncode != 0 else None,
            "label": args.label,
            "repository": str(ROOT),
            "git_head": commands["git-head"].stdout.strip() if git_head_ok else None,
            "git_dirty": (
                bool(commands["git-status"].stdout.strip().splitlines()[1:])
                if git_status_ok else None
            ),
            "repository_provenance": {
                "valid": git_head_ok and git_status_ok,
                "git_head_exit": commands["git-head"].returncode,
                "git_status_exit": commands["git-status"].returncode,
            },
            "build_flags": args.build_flags,
            "console_revision": args.console_revision,
            "expansion_pak": args.expansion_pak,
            "power_source": args.power_source,
            "notes": args.notes,
            "raw_sram": {
                "path": raw.name,
                "exists": raw_exists,
                "size": raw_size,
                "sha256": raw_digest,
                "expected_size": SRAM_BYTES,
                "validation": raw_validation,
            },
            "commands": {
                name: {"exit": cp.returncode} for name, cp in commands.items()
            } | {"sc64-download-save": {"exit": download.returncode},
                 "extractor": {"exit": extract.returncode if extract else None}},
            "telemetry_extraction": {
                "path": telemetry.name if telemetry_exists else None,
                "exit": extract.returncode if extract else None,
                "validation": extraction_validation,
                "validated": extraction_is_validated(extraction_validation),
                "complete": extraction_validation == "validated-complete",
                "partial": extraction_validation == "validated-partial",
                "salvage_only": extraction_validation == "salvage-only",
            },
            "artifacts": artifacts,
            "rom_telemetry_association": rom_association,
            "crash_symbolization": symbolization,
            "environment_files": environment_files,
            "payload_files": payload_files,
        }
        metadata_path = out / "metadata.json"
        guard_repo_path(metadata_path)
        metadata_path.write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")
        print(out)

        if download.returncode != 0:
            return download.returncode
        # A partial/incomplete benchmark is still a successfully captured bundle.
        return 0
    except BaseException as exc:
        write_failure_manifest(out, failure_stage, exc)
        raise
    finally:
        release_sc64_lock(sc64_lock)


if __name__ == "__main__":
    raise SystemExit(main())
