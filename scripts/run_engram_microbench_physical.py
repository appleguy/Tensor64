#!/usr/bin/env python3
"""Automated physical runner and strict SRAM telemetry verifier for Engram Microbenchmark.

Acquires SC64 exclusive hardware lock.
Uploads engram_microbench.z64 to physical N64 using fast libftdi backend.
Passively monitors guest completion over USB debug pipe without polling SRAM.
Captures durable SRAM (32 KiB) upon completion.
Strictly verifies telemetry against schema 25 and generates physical acceptance report.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
from pathlib import Path
import re
import select
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from sc64_lock import sc64_session, require_rom_status

DEPLOYER = ROOT / "dist/summercart64_payload/host-tools/sc64deployer"
EXTRACTOR = ROOT / "benchmarks/n64/extract_hardware_telemetry.py"


def discover_ports() -> tuple[str, str]:
    cp = subprocess.run([str(DEPLOYER), "list"], capture_output=True, text=True, check=True)
    ftdi_match = re.search(r"at port \[(ftdi://[^\]]+)\]", cp.stdout)
    serial_match = re.search(r"at port \[(serial://[^\]]+cu\.usbserial[^\]]*)\]", cp.stdout)
    if not serial_match:
        serial_match = re.search(r"at port \[(serial://[^\]]+)\]", cp.stdout)
    if not ftdi_match or not serial_match:
        raise RuntimeError(f"Could not find both ftdi and serial ports in deployer list:\n{cp.stdout}")
    return ftdi_match.group(1), serial_match.group(1)


def wait_for_guest(proc, timeout, log):
    deadline = time.monotonic() + timeout
    pending = ""
    terminal = None
    while time.monotonic() < deadline:
        ready, _, _ = select.select(
            [proc.stdout.fileno()], [], [],
            max(0, min(0.25, deadline - time.monotonic()))
        )
        if not ready:
            if proc.poll() is not None:
                break
            continue
        chunk = os.read(proc.stdout.fileno(), 65536)
        if not chunk:
            break
        text = chunk.decode("utf-8", errors="replace")
        log.write(text)
        log.flush()
        sys.stdout.write(text)
        sys.stdout.flush()
        pending += text
        while "\n" in pending:
            line, pending = pending.split("\n", 1)
            if "T64BENCH,SAVE_DMA_COMPLETE,DONE" in line:
                terminal = line.strip()
                break
        if terminal is not None:
            break
    return terminal


def parse_and_verify_telemetry(telemetry_text: str) -> dict:
    rows = telemetry_text.splitlines()
    schema_ok = False
    tests_found = {}
    overlap_metrics = {}

    for row in rows:
        row = row.strip()
        if not row:
            continue
        if row.startswith("META,schema=24,kind=engram_microbench"):
            schema_ok = True
        elif row.startswith("T64BENCH,ENGRAM_STAT,"):
            parts = dict(part.split("=", 1) for part in row.split(",")[2:])
            name = parts["test"]
            tests_found[name] = {
                "bytes": int(parts.get("bytes", 0)),
                "trials": int(parts["trials"]),
                "successes": int(parts["successes"]),
                "failures": int(parts["failures"]),
                "min_ticks": int(parts["min_ticks"]),
                "avg_ticks": int(parts["avg_ticks"]),
                "med_ticks": int(parts["med_ticks"]),
                "p90_ticks": int(parts["p90_ticks"]),
                "p95_ticks": int(parts["p95_ticks"]),
                "p99_ticks": int(parts["p99_ticks"]),
                "max_ticks": int(parts["max_ticks"]),
                "min_us": int(parts["min_us"]),
                "avg_us": int(parts["avg_us"]),
                "p50_us": int(parts["p50_us"]),
                "p95_us": int(parts["p95_us"]),
                "p99_us": int(parts["p99_us"]),
                "max_us": int(parts["max_us"]),
            }
        elif row.startswith("T64BENCH,ENGRAM_OVERLAP_ANALYSIS,"):
            parts = dict(part.split("=", 1) for part in row.split(",")[2:])
            overlap_metrics = {k: int(v) for k, v in parts.items()}

    required_tests = {
        "R4300_HASH_8HEADS",
        "PI_FETCH_UNCOALESCED_8X66B",
        "PI_FETCH_COALESCED_528B",
        "RSP_WORKLOAD_SOLO",
        "OVERLAPPED_PI_RSP",
        "ENGRAM_E2E_STEP",
    }
    missing = required_tests - set(tests_found.keys())
    if not schema_ok:
        raise ValueError("Telemetry missing schema=24 kind=engram_microbench")
    if missing:
        raise ValueError(f"Telemetry missing required tests: {missing}")

    return {
        "schema_verified": schema_ok,
        "tests": tests_found,
        "overlap_analysis": overlap_metrics,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--timeout", type=float, default=60.0)
    p.add_argument("--wait-lock", type=float, default=300.0, help="seconds to wait for lock if held")
    args = p.parse_args()

    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = Path("/Volumes/NVM/Tensor64-Private/working/t64q1/hardware") / f"engram_microbench_{ts}"

    rom_path = ROOT / "benchmarks/n64/engram_microbench.z64"
    elf_path = ROOT / "benchmarks/n64/build/engram_microbench.elf"

    if not rom_path.is_file() or not elf_path.is_file():
        raise SystemExit("ROM/ELF missing. Run make first.")

    require_rom_status(rom_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    with sc64_session("engram-microbench physical run", wait_timeout=args.wait_lock, hold_timeout=args.timeout + 120.0):
        proc = None
        try:
            shutil.copyfile(rom_path, out_dir / rom_path.name)
            shutil.copyfile(elf_path, out_dir / elf_path.name)

            ftdi_port, serial_port = discover_ports()
            print(f"Acquired SC64 lock.\n  Bulk port: {ftdi_port}\n  Debug port: {serial_port}", flush=True)

            print(f"Uploading {rom_path.name} via libftdi...", flush=True)
            upload_cmd = [str(DEPLOYER), "-p", ftdi_port, "upload", "--reboot", "--save-type", "sram", "--no-shadow", str(rom_path)]
            cp = subprocess.run(upload_cmd, capture_output=True, text=True, timeout=25)
            (out_dir / "upload.log").write_text(cp.stdout + cp.stderr)
            if cp.returncode != 0:
                raise RuntimeError(f"SC64 upload failed: {cp.stderr}")

            print("ROM uploaded and booting. Passively listening for guest completion...", flush=True)
            proc = subprocess.Popen(
                [str(DEPLOYER), "-p", serial_port, "debug", "--no-writeback"],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1
            )

            with (out_dir / "guest_usb.log").open("w") as log:
                terminal = wait_for_guest(proc, args.timeout, log)

            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()
            proc = None

            if not terminal:
                raise RuntimeError("Timed out waiting for guest completion signal")

            print(f"\nGuest finished with: {terminal}. Capturing durable SRAM...", flush=True)
            capture_dir = out_dir / "capture"
            capture_dir.mkdir(parents=True, exist_ok=True)
            save_path = capture_dir / "telemetry.sav"

            dl_cmd = [str(DEPLOYER), "-p", ftdi_port, "download", "save", str(save_path)]
            cp_dl = subprocess.run(dl_cmd, capture_output=True, text=True, timeout=10)
            (capture_dir / "download.log").write_text(cp_dl.stdout + cp_dl.stderr)
            if cp_dl.returncode != 0:
                raise RuntimeError(f"SRAM download failed: {cp_dl.stderr}")

            print("Extracting hardware telemetry from SRAM...", flush=True)
            telemetry_path = capture_dir / "telemetry.txt"
            ex_cmd = [
                sys.executable,
                str(EXTRACTOR),
                str(save_path),
                "--allow-partial",
                "-o",
                str(telemetry_path),
            ]
            cp_ex = subprocess.run(ex_cmd, capture_output=True, text=True)
            (capture_dir / "extractor.log").write_text(cp_ex.stdout + cp_ex.stderr)
            if cp_ex.returncode != 0:
                raise RuntimeError(f"Telemetry extraction failed: {cp_ex.stderr}")

            telemetry_text = telemetry_path.read_text()
            report = parse_and_verify_telemetry(telemetry_text)

            acceptance = {
                "classification": "MEASURED-PHYS",
                "benchmark": "engram_v2_on_device_microbench",
                "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "evidence_dir": str(out_dir),
                "rom_sha256": subprocess.check_output(["shasum", "-a", "256", str(rom_path)]).decode().split()[0],
                "results": report,
            }

            acc_path = out_dir / "acceptance.json"
            acc_path.write_text(json.dumps(acceptance, indent=2) + "\n")
            print("\n=== PHYSICAL ACCEPTANCE REPORT ===")
            print(json.dumps(acceptance, indent=2))
            print(f"\nEvidence written to: {acc_path}")

        finally:
            if proc is not None and proc.poll() is None:
                proc.terminate()


if __name__ == "__main__":
    main()
