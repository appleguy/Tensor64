#!/usr/bin/env python3
"""Run pi_timing_sweep_probe under the shared SC64 lock and verify the raw USB log.

Captures to /Volumes/NVM/Tensor64-Private/working/pi_timing_sweep_probe/captures/<UTC stamp>_<set>/.
The session parks the console (idle ROM) on exit.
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
from verify_pi_timing_sweep import verify as verify_sweep  # noqa: E402
from verify_pi_timing_v2_write import verify as verify_soak  # noqa: E402

DEPLOYER = ROOT / "dist/summercart64_payload/host-tools/sc64deployer"
PROBE_DIR = ROOT / "benchmarks/n64/pi_timing_sweep_probe"
DEFAULT_ROM = PROBE_DIR / "pi_timing_sweep_probe.z64"
CAPTURE_ROOT = Path("/Volumes/NVM/Tensor64-Private/working/pi_timing_sweep_probe/captures")
DONE_MARKER = "T64BENCH,PI_SWEEP_DONE,"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def detect_rom_set(rom_path: Path) -> str:
    # Check filename e.g. pi_timing_sweep_probe_B.z64
    m = re.search(r"_([ABCDE])\.z64$", rom_path.name)
    if m:
        return m.group(1)
    # Check ROM header title at offset 0x20
    try:
        with rom_path.open("rb") as f:
            f.seek(0x20)
            title = f.read(20).decode("ascii", errors="ignore")
            tm = re.search(r"PI Sweep ([ABCDE])", title)
            if tm:
                return tm.group(1)
    except Exception:
        pass
    return "A"


def discover_ports() -> tuple[str, str]:
    cp = subprocess.run([str(DEPLOYER), "list"], capture_output=True, text=True,
                        check=True, timeout=20)
    ftdi = re.search(r"at port \[(ftdi://[^\]]+)\]", cp.stdout)
    serial = (re.search(r"at port \[(serial://[^\]]+cu\.usbserial[^\]]*)\]", cp.stdout)
              or re.search(r"at port \[(serial://[^\]]+)\]", cp.stdout))
    if not ftdi or not serial:
        raise RuntimeError("deployer did not report both FTDI and debug ports")
    return ftdi.group(1), serial.group(1)


def run_deployer_info(port: str | None = None) -> tuple[str, dict[str, str]]:
    cmd = [str(DEPLOYER)]
    if port:
        cmd.extend(["-p", port])
    cmd.append("info")
    cp = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
    raw = cp.stdout + ("\n" + cp.stderr if cp.stderr else "")
    parsed: dict[str, str] = {}
    m = re.search(r"PI FIFO flags:\s+(.+)", raw)
    if m:
        parsed["pi_fifo_flags"] = m.group(1).strip()
    return raw, parsed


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
    ap.add_argument("--rom", type=Path, default=DEFAULT_ROM, help="path to probe ROM")
    ap.add_argument("--probe", choices=["sweep", "soak"], default="sweep", help="soak = pi_dom1_soak_probe (ROM set S)")
    ap.add_argument("--set", choices=["A", "B", "C", "D", "E", "S"], default=None, help="config set (A-E)")
    ap.add_argument("--timeout", type=float, default=600.0, help="seconds to wait for ROM completion")
    ap.add_argument("--wait-lock", type=float, default=300.0, help="seconds to wait for the SC64 lock")
    ap.add_argument("--output-root", type=Path, default=CAPTURE_ROOT)
    a = ap.parse_args()

    rom = a.rom.resolve()
    if not rom.is_file():
        raise SystemExit(f"ROM missing: {rom}; run make in {PROBE_DIR}")
    require_rom_status(rom)
    if not DEPLOYER.is_file():
        raise SystemExit(f"SC64 deployer missing: {DEPLOYER}")

    sweep_set = "S" if a.probe == "soak" else (a.set or detect_rom_set(rom))
    verify = verify_soak if a.probe == "soak" else verify_sweep
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = a.output_root / f"{stamp}_{sweep_set}"
    out.mkdir(parents=True, exist_ok=False)

    shutil.copy2(rom, out / rom.name)
    elf = rom.parent / f"build_{sweep_set}" / (f"pi_dom1_soak_probe_{sweep_set}.elf" if a.probe == "soak" else f"pi_timing_sweep_probe_{sweep_set}.elf")
    if elf.is_file():
        shutil.copy2(elf, out / elf.name)

    meta = {
        "evidence_class": "physical-hardware observation",
        "benchmark": "pi_dom1_soak_probe" if a.probe == "soak" else "pi_timing_sweep_probe",
        "set": sweep_set,
        "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "rom_sha256": sha256_file(rom),
        "rom_bytes": rom.stat().st_size,
    }

    proc = None
    try:
        with sc64_session("pi-timing-sweep-probe physical run", wait_timeout=a.wait_lock,
                          hold_timeout=a.timeout + 120.0, preflight_ping=True,
                          teardown_reboot=True):
            ftdi, serial = discover_ports()

            # Pre-upload deployer info
            info_before_raw, info_before_parsed = run_deployer_info(ftdi)
            (out / "info_before.txt").write_text(info_before_raw)
            meta["info_before"] = info_before_parsed
            meta["pi_fifo_flags_before"] = info_before_parsed.get("pi_fifo_flags")

            # Upload ROM
            up = subprocess.run([str(DEPLOYER), "-p", ftdi, "upload", "--reboot",
                                 "--save-type", "sram", "--no-shadow", str(rom)],
                                capture_output=True, text=True, timeout=300)
            (out / "upload.log").write_text(up.stdout + up.stderr)
            if up.returncode != 0:
                raise RuntimeError(f"upload failed; see {out / 'upload.log'}")

            # Debug session (stdin must stay open)
            proc = subprocess.Popen([str(DEPLOYER), "-p", serial, "debug", "--no-writeback"],
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    stderr=subprocess.STDOUT, bufsize=0)
            try:
                terminal = wait_for_guest(proc, a.timeout, out / "guest_usb.log")
            finally:
                stop_debug_process(proc)
                proc = None

            meta["terminal_marker"] = terminal

            # Post-run deployer info
            info_after_raw, info_after_parsed = run_deployer_info(ftdi)
            (out / "info_after.txt").write_text(info_after_raw)
            meta["info_after"] = info_after_parsed
            meta["pi_fifo_flags_after"] = info_after_parsed.get("pi_fifo_flags")

            if not terminal:
                raise TimeoutError(f"no {DONE_MARKER} within {a.timeout:g}s")

    except Exception as exc:
        meta["error"] = f"{type(exc).__name__}: {exc}"
        (out / "capture.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(f"FAILED: {meta['error']}", file=sys.stderr)
        return 1
    finally:
        stop_debug_process(proc)

    guest_log = out / "guest_usb.log"
    if guest_log.is_file():
        report = verify(guest_log.read_text(errors="replace"))
        (out / "verify_summary.json").write_text(json.dumps(report, indent=2) + "\n")
        meta["verdict"] = report["verdict"]
        meta["reasons"] = report["reasons"]
    else:
        meta["verdict"] = "FAIL"
        meta["reasons"] = ["guest_usb.log not created"]

    meta["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    (out / "capture.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"{meta.get('verdict', 'FAIL')}: {out}")
    return 0 if meta.get("verdict") == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
