#!/usr/bin/env python3
"""Automated physical runner and strict SRAM telemetry verifier for MicroSD Engram Probe.

Acquires SC64 exclusive hardware lock.
Uploads sd_engram_probe.z64 to physical N64 using fast libftdi backend.
Passively monitors guest completion over USB debug pipe without polling SRAM.
Captures durable SRAM (32 KiB) upon completion.
Strictly verifies telemetry against schema 23 and generates physical acceptance report.
Executes multiple repeat runs on physical console to measure spread and verify reproducibility.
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

from sc64_lock import sc64_session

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
    overlap_rows = []
    ffn_baselines = {}
    statuses = set()
    bench_events = set()

    for row in rows:
        row = row.strip()
        if not row:
            continue
        if row.startswith("META,schema=23,kind=sd_engram_probe"):
            schema_ok = True
        elif row.startswith("STATUS,"):
            parts = row.split(",")
            if len(parts) >= 3:
                statuses.add((parts[1], parts[2]))
        elif row.startswith("T64BENCH,SD_ENGRAM_PROBES_DONE,"):
            bench_events.add(("SD_ENGRAM_PROBES_DONE", row.split(",")[2]))
        elif row.startswith("T64BENCH,SD_ENGRAM_STAT,"):
            parts = dict(part.split("=", 1) for part in row.split(",")[2:])
            name = parts["test"]
            trials = int(parts["trials"])
            successes = int(parts["successes"])
            failures = int(parts["failures"])
            if failures != 0 or successes != trials:
                raise ValueError(f"Test {name} had failures: {failures}/{trials}")
            med_ticks = int(parts["med_ticks"])
            # In TICKS (46.875 MHz): ticks_to_us = ticks * 16 / 750
            avg_ticks = int(parts["avg_ticks"])
            avg_us = (avg_ticks * 16 + 375) // 750
            tests_found[name] = {
                "sectors": int(parts.get("sectors", 0)),
                "bytes": int(parts.get("bytes", 0)),
                "trials": trials,
                "successes": successes,
                "failures": failures,
                "min_ticks": int(parts["min_ticks"]),
                "avg_ticks": avg_ticks,
                "med_ticks": med_ticks,
                "p90_ticks": int(parts["p90_ticks"]),
                "p95_ticks": int(parts["p95_ticks"]),
                "p99_ticks": int(parts["p99_ticks"]),
                "max_ticks": int(parts["max_ticks"]),
                "p50_us": int(parts.get("p50_us", (med_ticks * 16 + 375) // 750)),
                "p95_us": int(parts.get("p95_us", (int(parts["p95_ticks"]) * 16 + 375) // 750)),
                "p99_us": int(parts.get("p99_us", (int(parts["p99_ticks"]) * 16 + 375) // 750)),
                "avg_us": avg_us,
            }
        elif row.startswith("T64BENCH,SD_FFN_BASELINE,"):
            parts = dict(part.split("=", 1) for part in row.split(",")[2:])
            ffn_baselines[int(parts["bytes"])] = {
                "trials": int(parts["trials"]),
                "min_ticks": int(parts["min_ticks"]),
                "avg_ticks": int(parts["avg_ticks"]),
                "max_ticks": int(parts["max_ticks"]),
                "avg_us": int(parts["avg_us"]),
            }
        elif row.startswith("T64BENCH,SD_OVERLAP_TOKEN_STEP,"):
            parts = dict(part.split("=", 1) for part in row.split(",")[2:])
            overlap_rows.append({
                "H": int(parts["H"]),
                "batch_sec": int(parts["batch_sec"]),
                "ffn_bytes": int(parts["ffn_bytes"]),
                "trials": int(parts["trials"]),
                "ffn_alone_us": int(parts["ffn_alone_us"]),
                "sd_rnd_us": int(parts["sd_rnd_us"]),
                "sd_batch_us": int(parts["sd_batch_us"]),
                "step_rnd_us": int(parts["step_rnd_us"]),
                "step_batch_us": int(parts["step_batch_us"]),
                "added_rnd_us": int(parts["added_rnd_us"]),
                "added_batch_us": int(parts["added_batch_us"]),
                "added_rnd_ms": float(parts["added_rnd_ms"]),
                "added_batch_ms": float(parts["added_batch_ms"]),
                "overlap_rnd_pct": int(parts["overlap_rnd_pct"]),
                "overlap_batch_pct": int(parts["overlap_batch_pct"]),
            })

    required_schema23_tests = {
        "RDRAM_RND_512B",
        "RDRAM_RND_1KB",
        "RDRAM_RND_2KB",
        "RDRAM_RND_4KB",
        "RDRAM_SEQ_512B",
        "TOP2_ENGRAM_SIM_512B",
    }
    missing = required_schema23_tests - set(tests_found.keys())
    if not schema_ok:
        raise ValueError("Telemetry missing schema=23 kind=sd_engram_probe")
    if missing:
        raise ValueError(f"Telemetry missing required schema-23 tests: {missing}")
    if ("sd_engram_probe", "passed") not in statuses:
        raise ValueError("Telemetry missing STATUS,sd_engram_probe,passed")
    if ("sd_geometry", "validated") not in statuses:
        raise ValueError("Telemetry missing STATUS,sd_geometry,validated")
    if ("sd_repeat_read", "passed") not in statuses:
        raise ValueError("Telemetry missing STATUS,sd_repeat_read,passed")
    if ("SD_ENGRAM_PROBES_DONE", "1") not in bench_events:
        raise ValueError("Telemetry missing T64BENCH,SD_ENGRAM_PROBES_DONE,1")

    return {
        "schema_verified": schema_ok,
        "tests": tests_found,
        "ffn_baselines": ffn_baselines,
        "overlap_token_steps": overlap_rows,
    }


def run_single_capture(run_idx: int, parent_dir: Path, timeout: float, wait_lock: float) -> dict:
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_dir = parent_dir / f"run_{run_idx}_{ts}"
    out_dir.mkdir(parents=True, exist_ok=True)

    rom_path = ROOT / "benchmarks/n64/sd_engram_probe.z64"
    elf_path = ROOT / "benchmarks/n64/build/tensor64_bench.elf"

    if not rom_path.is_file():
        raise SystemExit(f"ROM missing: {rom_path}. Run make first.")

    with sc64_session(f"sd-engram-probe physical run {run_idx}", wait_timeout=wait_lock, hold_timeout=timeout + 120.0):
        proc = None
        try:
            shutil.copyfile(rom_path, out_dir / rom_path.name)
            if elf_path.is_file():
                shutil.copyfile(elf_path, out_dir / elf_path.name)

            ftdi_port, serial_port = discover_ports()
            print(f"[Run {run_idx}] Acquired SC64 lock.\n  Bulk port: {ftdi_port}\n  Debug port: {serial_port}", flush=True)

            print(f"[Run {run_idx}] Uploading {rom_path.name} via libftdi...", flush=True)
            upload_cmd = [str(DEPLOYER), "-p", ftdi_port, "upload", "--reboot", "--save-type", "sram", "--no-shadow", str(rom_path)]
            cp = subprocess.run(upload_cmd, capture_output=True, text=True, timeout=25)
            (out_dir / "upload.log").write_text(cp.stdout + cp.stderr)
            if cp.returncode != 0:
                raise RuntimeError(f"SC64 upload failed: {cp.stderr}")

            print(f"[Run {run_idx}] ROM uploaded and booting. Passively listening for guest completion...", flush=True)
            proc = subprocess.Popen(
                [str(DEPLOYER), "-p", serial_port, "debug", "--no-writeback"],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1
            )

            with (out_dir / "guest_usb.log").open("w") as log:
                terminal = wait_for_guest(proc, timeout, log)

            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.kill()
            proc = None

            if not terminal:
                raise RuntimeError("Timed out waiting for guest completion signal")

            print(f"\n[Run {run_idx}] Guest finished with: {terminal}. Capturing durable SRAM...", flush=True)
            capture_dir = out_dir / "capture"
            capture_dir.mkdir(parents=True, exist_ok=True)
            save_path = capture_dir / "telemetry.sav"

            dl_cmd = [str(DEPLOYER), "-p", ftdi_port, "download", "save", str(save_path)]
            cp_dl = subprocess.run(dl_cmd, capture_output=True, text=True, timeout=10)
            (capture_dir / "download.log").write_text(cp_dl.stdout + cp_dl.stderr)
            if cp_dl.returncode != 0:
                raise RuntimeError(f"SRAM download failed: {cp_dl.stderr}")

            print(f"[Run {run_idx}] Extracting hardware telemetry from SRAM...", flush=True)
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

            rom_sha = subprocess.check_output(["shasum", "-a", "256", str(rom_path)]).decode().split()[0]
            acceptance = {
                "classification": "MEASURED-PHYS",
                "benchmark": "sd_engram_probe",
                "run_index": run_idx,
                "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "evidence_dir": str(out_dir),
                "rom_sha256": rom_sha,
                "results": report,
            }

            acc_path = out_dir / "acceptance.json"
            acc_path.write_text(json.dumps(acceptance, indent=2) + "\n")
            print(f"[Run {run_idx}] Acceptance written to: {acc_path}")
            return acceptance

        finally:
            if proc is not None and proc.poll() is None:
                proc.terminate()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--timeout", type=float, default=300.0, help="seconds to wait for guest run completion")
    p.add_argument("--wait-lock", type=float, default=300.0, help="seconds to wait for lock if held")
    p.add_argument("--repeats", type=int, default=3, help="number of physical repeat runs")
    args = p.parse_args()

    session_ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%S")
    parent_dir = Path("/Volumes/NVM/Tensor64-Private/working/t64q1/hardware") / f"sd_engram_probe_{session_ts}"
    parent_dir.mkdir(parents=True, exist_ok=True)
    print(f"Executing {args.repeats} physical console runs under:\n  {parent_dir}\n", flush=True)

    all_runs = []
    for r in range(1, args.repeats + 1):
        print(f"\n==========================================")
        print(f"=== PHYSICAL RUN {r}/{args.repeats} ===")
        print(f"==========================================", flush=True)
        acc = run_single_capture(r, parent_dir, args.timeout, args.wait_lock)
        all_runs.append(acc)
        if r < args.repeats:
            time.sleep(2)  # brief settle time

    # Write multi-run consolidated report
    summary = {
        "classification": "MEASURED-PHYS",
        "benchmark": "sd_engram_probe",
        "session_timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "repeats": len(all_runs),
        "evidence_root": str(parent_dir),
        "runs": all_runs,
    }
    summary_path = parent_dir / "consolidated_acceptance.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nConsolidated acceptance written to:\n  {summary_path}")


if __name__ == "__main__":
    main()
