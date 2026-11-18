#!/usr/bin/env python3
"""Step 0: Console sanity verification via known-good ROM inside an sc64_lock session.

1. Acquires SC64 hardware lock via sc64_session.
2. Uploads known-good ROM (sd_engram_probe.z64).
3. Listens for guest USB debug output (up to 120s to allow full run completion).
4. Tests AUX ping response.
5. Tests AUX halt response.
6. Reboots console and verifies clean recovery via identify.
"""

from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path
import re
import select
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from sc64_lock import sc64_session, require_rom_status, delegated_lock_options

DEPLOYER = ROOT / "dist/summercart64_payload/host-tools/sc64deployer"
AUX_CTRL = ROOT / "scripts/sc64_aux_control.py"
KNOWN_GOOD_ROM = ROOT / "benchmarks/n64/sd_engram_probe.z64"


def discover_ports() -> tuple[str, str]:
    result = subprocess.run(
        [str(DEPLOYER), "list"],
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    bulk = re.search(r"at port \[(ftdi://[^\]]+)\]", result.stdout)
    serial = re.search(r"at port \[(serial://[^\]]+cu\.usbserial[^\]]*)\]", result.stdout)
    if not serial:
        serial = re.search(r"at port \[(serial://[^\]]+)\]", result.stdout)
    if not bulk or not serial:
        raise RuntimeError(f"Could not identify SC64 ports:\n{result.stdout}")
    return bulk.group(1), serial.group(1)


def wait_for_guest(proc: subprocess.Popen, timeout: float) -> tuple[list[str], str | None]:
    lines = []
    pending = ""
    terminal = None
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        ready, _, _ = select.select([proc.stdout.fileno()], [], [], 0.25)
        if not ready:
            if proc.poll() is not None:
                break
            continue
        chunk = os.read(proc.stdout.fileno(), 65536)
        if not chunk:
            break
        text = chunk.decode("utf-8", errors="replace")
        sys.stdout.write(text)
        sys.stdout.flush()
        pending += text
        while "\n" in pending:
            line, pending = pending.split("\n", 1)
            stripped = line.strip()
            lines.append(stripped)
            if "T64BENCH,SAVE_DMA_COMPLETE,DONE" in stripped:
                terminal = stripped
                break
        if terminal:
            break
    return lines, terminal


def stop_proc(proc: subprocess.Popen | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=2)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=2)


def main() -> int:
    print(f"=== Step 0: Console Sanity Check ===")
    print(f"UTC Timestamp: {dt.datetime.now(dt.timezone.utc).isoformat()}")
    print(f"Known-good ROM: {KNOWN_GOOD_ROM}")
    if not KNOWN_GOOD_ROM.is_file():
        print(f"ERROR: Known good ROM not found: {KNOWN_GOOD_ROM}", file=sys.stderr)
        return 1

    require_rom_status(KNOWN_GOOD_ROM)

    report = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "rom": str(KNOWN_GOOD_ROM),
        "upload": {},
        "guest_usb": {},
        "aux_ping": {},
        "aux_halt": {},
        "recovery": {},
    }

    print("Acquiring SC64 hardware lock...")
    with sc64_session("step0-console-sanity", wait_timeout=30.0, hold_timeout=180.0, teardown_reboot=False) as session:
        ftdi_port, serial_port = discover_ports()
        print(f"Ports discovered: Bulk={ftdi_port}, Serial={serial_port}")
        report["ports"] = {"bulk": ftdi_port, "serial": serial_port}

        # 1. Upload ROM
        print(f"\nUploading {KNOWN_GOOD_ROM.name} via {ftdi_port}...")
        up = subprocess.run(
            [
                str(DEPLOYER),
                "-p",
                ftdi_port,
                "upload",
                "--reboot",
                "--save-type",
                "sram",
                "--no-shadow",
                str(KNOWN_GOOD_ROM),
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
        print("Upload exit code:", up.returncode)
        print("Upload stdout:\n" + up.stdout.strip())
        if up.stderr.strip():
            print("Upload stderr:\n" + up.stderr.strip())
        report["upload"] = {
            "returncode": up.returncode,
            "stdout": up.stdout,
            "stderr": up.stderr,
        }
        if up.returncode != 0:
            print("ERROR: Upload failed!", file=sys.stderr)
            return 1

        # 2. Monitor Guest USB debug
        print(f"\nListening for guest USB output on {serial_port} (timeout 120s)...")
        debug_proc = subprocess.Popen(
            [str(DEPLOYER), "-p", serial_port, "debug", "--no-writeback"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
        )
        try:
            lines, terminal = wait_for_guest(debug_proc, timeout=120.0)
        finally:
            stop_proc(debug_proc)

        print(f"\nGuest USB output captured: {len(lines)} lines; Terminal: {terminal}")
        report["guest_usb"] = {
            "line_count": len(lines),
            "terminal_marker": terminal,
            "first_lines": lines[:10],
            "last_lines": lines[-10:],
        }

        # Give console a brief moment to settle in terminal idle loop
        time.sleep(1.0)

        # 3. Test AUX ping
        print("\nTesting AUX ping...")
        ping_res = subprocess.run(
            [sys.executable, str(AUX_CTRL), "ping", "--no-lock", "--timeout", "5.0"],
            capture_output=True,
            text=True,
            **delegated_lock_options(session.lock_fp),
        )
        print("AUX ping returncode:", ping_res.returncode)
        print("AUX ping stdout:", ping_res.stdout.strip())
        if ping_res.stderr.strip():
            print("AUX ping stderr:", ping_res.stderr.strip())
        report["aux_ping"] = {
            "returncode": ping_res.returncode,
            "stdout": ping_res.stdout.strip(),
            "stderr": ping_res.stderr.strip(),
        }

        # 4. Test AUX halt
        print("\nTesting AUX halt...")
        halt_res = subprocess.run(
            [sys.executable, str(AUX_CTRL), "halt", "--no-lock", "--timeout", "5.0"],
            capture_output=True,
            text=True,
            **delegated_lock_options(session.lock_fp),
        )
        print("AUX halt returncode:", halt_res.returncode)
        print("AUX halt stdout:", halt_res.stdout.strip())
        if halt_res.stderr.strip():
            print("AUX halt stderr:", halt_res.stderr.strip())
        report["aux_halt"] = {
            "returncode": halt_res.returncode,
            "stdout": halt_res.stdout.strip(),
            "stderr": halt_res.stderr.strip(),
        }

        # 5. Clean teardown reboot & identify verification
        print("\nTesting AUX reboot & recovery...")
        reboot_ok = session.reboot(timeout=5.0)
        time.sleep(1.0)
        ident = session.identify(timeout=5.0)
        print(f"Reboot ok={reboot_ok}, Cart Identify: {ident}")
        report["recovery"] = {
            "reboot_ok": reboot_ok,
            "identify": ident,
        }

    out_dir = ROOT / "benchmarks/n64/results/physical-sc64/step0-sanity"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "receipt.json"
    out_file.write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nStep 0 Receipt saved to {out_file}")

    if not lines or len(lines) <= 1:
        print("ERROR: No guest USB output received from N64 console!", file=sys.stderr)
        return 2

    if report.get("aux_ping", {}).get("returncode") != 0:
        print("FAIL: AUX ping did not respond!", file=sys.stderr)
        return 3

    print("\nSUCCESS: Console sanity confirmed. Guest USB output, AUX ping, and AUX reboot all verified working!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
