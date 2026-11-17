#!/usr/bin/env python3
"""Upload and capture the RSP weight-format benchmark through sc64_session."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import select
import shutil
import subprocess
import sys
import time

import sc64_live as live
from sc64_lock import sc64_session

ROOT = Path(__file__).resolve().parents[1]
PRIVATE_ROOT = Path("/Volumes/NVM/Tensor64-Private/working").resolve()
VARIANTS = {
    "w16", "w8_lpv", "w8_luv", "w4_serial", "w4_grouped", "w4_swpipe", "w4_dualfill"
}
MARKERS = (b"T64BENCH,BEGIN", b"T64BENCH,KERNEL,", b"T64BENCH,DMA,",
           b"T64BENCH,DEQUANT,", b"T64BENCH,HANDOFF,", b"T64BENCH,END")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git_output(*args: str, cwd: Path = ROOT) -> str:
    return subprocess.run(["git", *args], cwd=cwd, check=True,
                          capture_output=True, text=True).stdout.strip()


def write_json(path: Path, value: dict[str, object]) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rom", required=True, type=Path)
    parser.add_argument("--source-root", required=True, type=Path)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--wait-lock", type=float, default=3600.0)
    parser.add_argument("--port")
    args = parser.parse_args()

    if not 0 < args.timeout <= 3000 or not 0 <= args.wait_lock <= 3600:
        parser.error("timeout must be <=3000s and lock wait <=3600s")
    rom, source_root, output = args.rom.resolve(), args.source_root.resolve(), args.output.resolve()
    if not rom.is_file() or not source_root.is_dir():
        parser.error("ROM and source root must exist")
    try:
        output.relative_to(PRIVATE_ROOT)
    except ValueError:
        parser.error(f"output must be under {PRIVATE_ROOT}")
    if output.exists():
        parser.error("output directory must be new")

    live.guard()
    pin = live.pin_record()
    if not pin["all_modules_match"]:
        raise RuntimeError("loaded repository modules do not match the pinned commit")
    rom_repo = Path(git_output("rev-parse", "--show-toplevel", cwd=source_root))
    rom_rel = rom.relative_to(rom_repo)
    rom_commit = git_output("rev-parse", "HEAD", cwd=rom_repo)
    if git_output("status", "--porcelain", "--", str(rom_rel), cwd=rom_repo):
        raise RuntimeError("ROM input is dirty in its source worktree")
    source_hashes = {
        str(path.relative_to(source_root)): sha256(path)
        for path in sorted(source_root.rglob("*"))
        if path.is_file() and (path.suffix in {".c", ".h", ".S", ".py"} or path.name == "Makefile")
    }
    rom_hash, deployer_hash = sha256(rom), sha256(live.DEPLOYER)
    output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(rom, output / rom.name)
    elf = rom.with_name("obj") / "rsp_weight_format_bench.elf"
    if elf.is_file():
        shutil.copy2(elf, output / elf.name)

    receipt: dict[str, object] = {
        "schema": "t64-rsp-weight-format-physical-v1",
        "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "status": "starting",
        "console_source_commit": args.source_commit,
        "rom_worktree_commit": rom_commit,
        "rom_sha256": rom_hash,
        "elf_sha256": sha256(elf) if elf.is_file() else None,
        "deployer_sha256": deployer_hash,
        "source_sha256": source_hashes,
        "runner_commit": git_output("rev-parse", "HEAD"),
        "repo_pin": pin,
        "python": sys.version,
        "platform": platform.platform(),
        "wait_lock_seconds": args.wait_lock,
        "hold_timeout_seconds": args.timeout + 180.0,
        "AUX_or_SRAM_polled_during_timing": False,
    }
    receipt_path = output / "capture.json"
    write_json(receipt_path, receipt)
    proc = None
    log_path = output / "guest_usb.bin"
    try:
        with sc64_session("RSP weight-format microbench", wait_timeout=args.wait_lock,
                          hold_timeout=args.timeout + 180.0, preflight_ping=True,
                          teardown_reboot=True) as session:
            port = live.choose_port(args.port)
            receipt["port"] = port
            identify = live.deployer_cmd(port, ["identify"], timeout=30.0)
            (output / "identify.log").write_text(identify.stdout + identify.stderr, encoding="utf-8")
            if identify.returncode:
                raise RuntimeError("SC64 identify failed")
            upload = live.deployer_cmd(port, ["upload", "--reboot", "--no-shadow", str(rom)], timeout=180.0)
            (output / "upload.log").write_text(upload.stdout + upload.stderr, encoding="utf-8")
            if upload.returncode:
                raise RuntimeError("SC64 ROM upload failed")
            session.record_rom(rom)
            receipt["upload_sha256"] = rom_hash
            receipt["uploaded_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
            write_json(receipt_path, receipt)

            proc = live.debug_process_bytes(port)
            pending = b""
            deadline = time.monotonic() + args.timeout
            done = False
            crashed = False
            with log_path.open("xb") as log:
                while time.monotonic() < deadline and not done and not crashed:
                    if proc.stdout is None:
                        raise RuntimeError("SC64 debug stream has no stdout")
                    ready, _, _ = select.select([proc.stdout.fileno()], [], [], 0.25)
                    if not ready:
                        if proc.poll() is not None:
                            break
                        continue
                    chunk = os.read(proc.stdout.fileno(), 65536)
                    if not chunk:
                        break
                    log.write(chunk)
                    log.flush()
                    pending += chunk
                    while b"\n" in pending:
                        line, pending = pending.split(b"\n", 1)
                        crashed |= b"T64BENCH,CRASH," in line or b"TENSOR64 CPU EXCEPTION" in line
                        done |= line.startswith(b"T64BENCH,END")
            live.terminate_child(proc)
            proc = None
            raw = log_path.read_bytes()
            markers = [marker.decode("ascii") for marker in MARKERS if marker in raw]
            kernel_lines = [line for line in raw.splitlines() if line.startswith(b"T64BENCH,KERNEL,")]
            seen = {match.decode("ascii") for line in kernel_lines
                    if (match := re.search(rb"variant=([a-z0-9_]+)", line))}
            nonzero = [line.decode("utf-8", errors="replace") for line in kernel_lines
                       if (match := re.search(rb"max_err=([0-9.eE+-]+)", line)) and float(match.group(1)) != 0.0]
            malformed_kernel_rows = [line.decode("utf-8", errors="replace") for line in kernel_lines
                                     if not re.search(rb"max_err=([0-9.eE+-]+)", line)]
            missing_markers = [marker.decode("ascii") for marker in MARKERS if marker not in raw]
            missing_variants = sorted(VARIANTS - seen)
            receipt.update({
                "completed_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "markers_seen": markers,
                "kernel_variants_seen": sorted(seen),
                "kernel_nonzero_max_err": nonzero,
                "kernel_rows_missing_max_err": malformed_kernel_rows,
                "missing_markers": missing_markers,
                "missing_variants": missing_variants,
                "guest_done": done,
                "guest_crashed": crashed,
                "status": "complete" if done and not crashed and not missing_markers and not missing_variants and not nonzero and not malformed_kernel_rows else "attention",
            })
            session.record_result("OK" if receipt["status"] == "complete" else "FAIL")
            write_json(receipt_path, receipt)
    except Exception as exc:
        receipt.update({"status": "failed", "error": str(exc),
                        "completed_utc": dt.datetime.now(dt.timezone.utc).isoformat()})
        write_json(receipt_path, receipt)
        raise
    finally:
        live.terminate_child(proc)

    if log_path.exists():
        (output / "guest_usb.log").write_text(log_path.read_bytes().decode("utf-8", errors="replace"), encoding="utf-8")
    print(json.dumps({"status": receipt["status"], "capture": str(output),
                      "kernel_variants": receipt.get("kernel_variants_seen", []),
                      "kernel_nonzero_max_err": receipt.get("kernel_nonzero_max_err", [])}, indent=2))
    return 0 if receipt["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
