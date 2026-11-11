#!/usr/bin/env python3
"""Run sd_pi_overlap_probe under the shared SC64 lock and verify the raw USB log.

Captures to /Volumes/NVM/Tensor64-Private/working/sd_pi_overlap_probe/captures/<UTC stamp>/.
The ROM only reads the SD card. The session parks the console (idle ROM) on exit.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import select
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "experiments/t64_quality"))

from sc64_lock import sc64_session, require_rom_status  # noqa: E402
from verify_sd_pi_overlap import verify  # noqa: E402

DEPLOYER = ROOT / "dist/summercart64_payload/host-tools/sc64deployer"
PROBE_DIR = ROOT / "benchmarks/n64/sd_pi_overlap_probe"
ROM = PROBE_DIR / "sd_pi_overlap_probe.z64"
ELF = PROBE_DIR / "build/sd_pi_overlap_probe.elf"
CAPTURE_ROOT = Path("/Volumes/NVM/Tensor64-Private/working/sd_pi_overlap_probe/captures")
DONE_MARKER = "T64BENCH,OVERLAP_DONE,"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def discover_ports() -> tuple[str, str]:
    cp = subprocess.run([str(DEPLOYER), "list"], capture_output=True, text=True,
                        check=True, timeout=20)
    ftdi = re.search(r"at port \[(ftdi://[^\]]+)\]", cp.stdout)
    serial = (re.search(r"at port \[(serial://[^\]]+cu\.usbserial[^\]]*)\]", cp.stdout)
              or re.search(r"at port \[(serial://[^\]]+)\]", cp.stdout))
    if not ftdi or not serial:
        raise RuntimeError("deployer did not report both FTDI and debug ports")
    return ftdi.group(1), serial.group(1)


def wait_for_guest(proc: subprocess.Popen, timeout_s: float, log_path: Path) -> str | None:
    deadline = time.monotonic() + timeout_s
    pending = ""
    with log_path.open("wb") as log:
        while time.monotonic() < deadline:
            ready, _, _ = select.select([proc.stdout.fileno()], [], [],
                                        max(0.0, min(0.25, deadline - time.monotonic())))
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
                if DONE_MARKER in line:
                    return line.strip()
    return None


def stop_debug_process(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=2)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=2)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--timeout", type=float, default=900.0, help="seconds to wait for ROM completion")
    ap.add_argument("--wait-lock", type=float, default=300.0, help="seconds to wait for the SC64 lock")
    ap.add_argument("--output-root", type=Path, default=CAPTURE_ROOT)
    a = ap.parse_args()
    if not ROM.is_file():
        raise SystemExit(f"ROM missing: {ROM}; run make in {PROBE_DIR}")
    require_rom_status(ROM)
    if not DEPLOYER.is_file():
        raise SystemExit(f"SC64 deployer missing: {DEPLOYER}")

    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = a.output_root / stamp
    out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(ROM, out / ROM.name)
    if ELF.is_file():
        shutil.copy2(ELF, out / ELF.name)
    meta = {"evidence_class": "physical-hardware observation", "benchmark": "sd_pi_overlap_probe",
            "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "rom_sha256": sha256_file(ROM), "rom_bytes": ROM.stat().st_size}
    proc = None
    try:
        with sc64_session("sd-pi-overlap-probe physical run", wait_timeout=a.wait_lock,
                          hold_timeout=a.timeout + 120.0, preflight_ping=True,
                          teardown_reboot=True):
            ftdi, serial = discover_ports()
            up = subprocess.run([str(DEPLOYER), "-p", ftdi, "upload", "--reboot",
                                 "--save-type", "sram", "--no-shadow", str(ROM)],
                                capture_output=True, text=True, timeout=30)
            (out / "upload.log").write_text(up.stdout + up.stderr)
            if up.returncode != 0:
                raise RuntimeError(f"upload failed; see {out / 'upload.log'}")
            # stdin must stay open: sc64deployer debug stops on stdin EOF.
            proc = subprocess.Popen([str(DEPLOYER), "-p", serial, "debug", "--no-writeback"],
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, bufsize=0)
            try:
                terminal = wait_for_guest(proc, a.timeout, out / "guest_usb.log")
            finally:
                stop_debug_process(proc)
                proc = None
            meta["terminal_marker"] = terminal
            if not terminal:
                raise TimeoutError(f"no {DONE_MARKER} within {a.timeout:g}s")
    except Exception as exc:
        meta["error"] = f"{type(exc).__name__}: {exc}"
        (out / "capture.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(f"FAILED: {meta['error']}", file=sys.stderr)
        return 1
    finally:
        stop_debug_process(proc)

    report = verify((out / "guest_usb.log").read_text(errors="replace"))
    (out / "verify_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    meta["verdict"] = report["verdict"]
    meta["reasons"] = report["reasons"]
    meta["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    (out / "capture.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"{report['verdict']}: {out}")
    return 0 if report["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
