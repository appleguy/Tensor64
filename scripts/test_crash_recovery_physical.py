#!/usr/bin/env python3
"""Physical acceptance test for CPU, RSP, assert, and assertf crash recovery.

For each selected probe ROM, verify a typed T64BENCH,CRASH line, bounded AUX
poll expiry, guest-requested AUX reboot, and post-reboot cart responsiveness.
Run only while holding the SC64 session lock.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import select
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import sc64_live as live
from sc64_lock import sc64_session

PROBE_DIR = ROOT / "benchmarks/n64/crash_test_probe"


def run_case(session, port: str, case: str) -> int:
    probe_rom = PROBE_DIR / f"crash_test_probe_{case}.z64"
    if not probe_rom.is_file():
        print(f"Error: {probe_rom} not found. Build it with make in crash_test_probe first.", file=sys.stderr)
        return 1

    print(f"[test_crash] Starting {case} crash recovery test with {probe_rom.name}...")

    cp = live.deployer_cmd(port, ["upload", "--reboot", "--save-type", "none", "--no-shadow", str(probe_rom)], timeout=20)
    if cp.returncode != 0:
        print(f"[test_crash] Upload failed:\n{cp.stderr}", file=sys.stderr)
        return 1

    print(f"[test_crash] Listening for kind={case} and AUX auto-reboot telemetry...")
    proc = live.debug_process(port)
    crash_observed = False
    reboot_observed = False
    crash_marker = f"T64BENCH,CRASH,kind={case}"
    reboot_marker = "T64BENCH,CRASH_AUTO_REBOOT"
    deadline = time.monotonic() + 30.0
    pending = ""

    try:
        while time.monotonic() < deadline:
            ready, _, _ = select.select([proc.stdout.fileno()], [], [], 0.5)
            if ready:
                chunk = os.read(proc.stdout.fileno(), 4096)
                if not chunk:
                    break
                text = chunk.decode("utf-8", errors="replace")
                sys.stdout.write(text)
                sys.stdout.flush()
                pending = (pending + text)[-16384:]

                crash_at = pending.find(crash_marker)
                reboot_at = pending.find(reboot_marker)
                if crash_at >= 0 and (reboot_at < 0 or crash_at < reboot_at):
                    crash_observed = True
                if reboot_at >= 0:
                    reboot_observed = True
                    break
            elif proc.poll() is not None:
                break
    finally:
        live.terminate_child(proc)

    print(f"\n[test_crash] {case}: crash_observed={crash_observed}, reboot_observed={reboot_observed}")
    if not crash_observed:
        print(f"[test_crash] FAIL: Did not observe kind={case} crash telemetry", file=sys.stderr)
        return 2

    if not reboot_observed:
        print("[test_crash] FAIL: Did not observe bounded AUX auto-reboot signal", file=sys.stderr)
        return 3

    print("[test_crash] Waiting 2s for guest AUX reboot and cart re-initialization...")
    time.sleep(2.0)
    identity = session.identify(timeout=5.0)
    print(f"[test_crash] AUX reboot acknowledged; cart responded: {identity}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case", action="append", choices=("rsp", "assert", "assertf", "cpu"),
        help="probe to run; repeat to select several (default: rsp, assert, assertf)",
    )
    args = parser.parse_args()
    cases = args.case or ["rsp", "assert", "assertf"]

    print("[test_crash] Starting physical crash recovery acceptance...")
    with sc64_session("crash-recovery-test", wait_timeout=30.0, teardown_reboot=False) as session:
        port = live.choose_port()
        print(f"[test_crash] Session active on port: {port}")
        for case in cases:
            result = run_case(session, port, case)
            if result:
                return result

    print("[test_crash] SUCCESS: all selected crash paths recovered autonomously.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
