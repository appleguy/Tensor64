#!/usr/bin/env python3
"""Run the SD tail probe under the shared SC64 lock and save raw USB logs."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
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
sys.path.insert(0, str(ROOT / "scripts"))

from sc64_lock import sc64_session, require_rom_status
from sd_tail_probe_capture import parse_and_verify_telemetry

DEPLOYER = ROOT / "dist/summercart64_payload/host-tools/sc64deployer"
ROM = ROOT / "benchmarks/n64/sd_tail_probe/sd_tail_probe.z64"
ELF = ROOT / "benchmarks/n64/sd_tail_probe/build/sd_tail_probe.elf"
DEFAULT_EVIDENCE_ROOT = ROOT / "benchmarks/n64/results/physical-sc64"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def discover_ports() -> tuple[str, str]:
    cp = subprocess.run([str(DEPLOYER), "list"], capture_output=True,
                         text=True, check=True, timeout=20)
    ftdi = re.search(r"at port \[(ftdi://[^\]]+)\]", cp.stdout)
    serial = re.search(r"at port \[(serial://[^\]]+cu\.usbserial[^\]]*)\]", cp.stdout)
    if not serial:
        serial = re.search(r"at port \[(serial://[^\]]+)\]", cp.stdout)
    if not ftdi or not serial:
        raise RuntimeError("deployer did not report both FTDI and debug ports")
    return ftdi.group(1), serial.group(1)


def wait_for_guest(proc: subprocess.Popen, timeout_s: float, log_path: Path) -> str | None:
    deadline = time.monotonic() + timeout_s
    pending = ""
    terminal = None
    with log_path.open("wb") as log:
        while time.monotonic() < deadline:
            ready, _, _ = select.select(
                [proc.stdout.fileno()], [], [],
                max(0.0, min(0.25, deadline - time.monotonic())),
            )
            if not ready:
                if proc.poll() is not None:
                    break
                continue
            chunk = os.read(proc.stdout.fileno(), 65536)
            if not chunk:
                break
            log.write(chunk)
            log.flush()
            text = chunk.decode("utf-8", errors="replace")
            sys.stdout.write(text)
            sys.stdout.flush()
            pending += text
            while "\n" in pending:
                line, pending = pending.split("\n", 1)
                if "T64BENCH,SD_TAIL_DONE," in line:
                    terminal = line.strip()
                    return terminal
    return terminal


def stop_debug_process(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=2)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=2)


def run_once(run_index: int, output_dir: Path, timeout_s: float,
             wait_lock_s: float) -> dict:
    if not ROM.is_file():
        raise FileNotFoundError(f"ROM missing: {ROM}; build it before HIL")
    require_rom_status(ROM)
    if not DEPLOYER.is_file():
        raise FileNotFoundError(f"SC64 deployer missing: {DEPLOYER}")
    run_dir = output_dir / f"run_{run_index:02d}"
    run_dir.mkdir(parents=True, exist_ok=False)
    rom_copy = run_dir / ROM.name
    shutil.copy2(ROM, rom_copy)
    elf_sha = sha256_file(ELF) if ELF.is_file() else None
    if ELF.is_file():
        shutil.copy2(ELF, run_dir / ELF.name)

    lock_action = f"sd-tail-probe physical run {run_index}"
    proc = None
    result = {
        "evidence_class": "physical-hardware observation",
        "benchmark": "sd_tail_probe",
        "run_index": run_index,
        "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "rom_path": str(ROM),
        "rom_sha256": sha256_file(ROM),
        "rom_bytes": ROM.stat().st_size,
        "elf_sha256": elf_sha,
        "run_dir": str(run_dir),
        "hardware_identity": {
            "console_region_board": "operator to record",
            "sc64_board_firmware_gateware": "operator to record",
            "sd_card_identity_and_state": "operator to record",
        },
    }
    try:
        with sc64_session(lock_action, wait_timeout=wait_lock_s,
                          hold_timeout=timeout_s + 120.0,
                          preflight_ping=True, teardown_reboot=True):
            ftdi_port, serial_port = discover_ports()
            result["ftdi_port"] = ftdi_port
            result["debug_port"] = serial_port

            upload_cmd = [str(DEPLOYER), "-p", ftdi_port, "upload", "--reboot",
                          "--save-type", "sram", "--no-shadow", str(ROM)]
            uploaded = subprocess.run(upload_cmd, capture_output=True, text=True,
                                      timeout=30)
            (run_dir / "upload.log").write_text(uploaded.stdout + uploaded.stderr)
            result["upload_returncode"] = uploaded.returncode
            if uploaded.returncode != 0:
                raise RuntimeError(f"SC64 ROM upload failed; see {run_dir / 'upload.log'}")

            debug_cmd = [str(DEPLOYER), "-p", serial_port, "debug", "--no-writeback"]
            # stdin must stay open: sc64deployer debug stops on stdin EOF (as sc64_live.debug_process does).
            proc = subprocess.Popen(debug_cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, bufsize=0)
            debug_start = time.monotonic()
            try:
                terminal = wait_for_guest(proc, timeout_s, run_dir / "guest_usb.log")
                result["terminal_marker"] = terminal
                if not terminal:
                    raise TimeoutError(f"guest completion marker absent after {time.monotonic() - debug_start:.1f}s "
                                       f"(limit {timeout_s:g}s; debug exit code {proc.poll()})")
            finally:
                # Close the debug transport before sc64_session's teardown reboot.
                stop_debug_process(proc)
                proc = None

        telemetry_text = (run_dir / "guest_usb.log").read_text(errors="replace")
        report = parse_and_verify_telemetry(telemetry_text)
        result["run_status"] = "complete_pass" if report["passed"] else "complete_fail"
        result["telemetry"] = report
        result["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        (run_dir / "capture.json").write_text(json.dumps(result, indent=2) + "\n")
        print(f"Run {run_index}: {result['run_status']} — {run_dir / 'capture.json'}")
        return result
    except Exception as exc:
        result["run_status"] = "incomplete"
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        (run_dir / "capture.json").write_text(json.dumps(result, indent=2) + "\n")
        raise
    finally:
        stop_debug_process(proc)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=float, default=420.0,
                        help="seconds to wait for ROM completion (default: 420)")
    parser.add_argument("--wait-lock", type=float, default=300.0,
                        help="seconds to wait for SC64 lock (default: 300)")
    parser.add_argument("--repeats", type=int, default=1,
                        help="number of serialized physical runs (default: 1)")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_EVIDENCE_ROOT,
                        help="private physical-sc64 evidence root")
    args = parser.parse_args()
    if args.timeout <= 0 or args.wait_lock < 0 or args.repeats < 1:
        parser.error("timeout must be positive, wait-lock nonnegative, and repeats >= 1")

    stamp = dt.datetime.now().astimezone().strftime("%Y-%m-%d_%H%M%S")
    output_dir = args.output_root / f"sd-tail-{stamp}"
    output_dir.mkdir(parents=True, exist_ok=False)
    print(f"SD tail probe physical capture root: {output_dir}", flush=True)
    (output_dir / "invocation.json").write_text(json.dumps({
        "command": ["python3", "scripts/run_sd_tail_probe_physical.py",
                    "--timeout", str(args.timeout), "--wait-lock", str(args.wait_lock),
                    "--repeats", str(args.repeats)],
        "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "rom": str(ROM),
        "rom_sha256": sha256_file(ROM) if ROM.is_file() else None,
        "repeats": args.repeats,
    }, indent=2) + "\n")

    runs = []
    for index in range(1, args.repeats + 1):
        runs.append(run_once(index, output_dir, args.timeout, args.wait_lock))
    summary = {
        "evidence_class": "physical-hardware observation",
        "benchmark": "sd_tail_probe",
        "finished_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "run_count": len(runs),
        "all_passed": all(run["run_status"] == "complete_pass" for run in runs),
        "runs": runs,
    }
    (output_dir / "consolidated_capture.json").write_text(json.dumps(summary, indent=2) + "\n")
    return 0 if summary["all_passed"] else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"sd tail probe physical run failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise SystemExit(1)
