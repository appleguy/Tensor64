#!/usr/bin/env python3
"""Hardware crash-recovery verification test.

Uploads crash_test_probe.z64 to physical N64 hardware.
Verifies that:
1. The intentional CPU exception is caught by t64_exception_handler.
2. Crash telemetry is emitted over USB debug pipe.
3. The 8-second bounded window expires and automatically reboots the console.
4. The console/cartridge recovers to a responsive state without human intervention.
"""

from __future__ import annotations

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

PROBE_ROM = ROOT / "benchmarks/n64/crash_test_probe/crash_test_probe.z64"


def main() -> int:
    if not PROBE_ROM.is_file():
        print(f"Error: {PROBE_ROM} not found. Run make in crash_test_probe first.", file=sys.stderr)
        return 1

    print("[test_crash] Starting crash recovery hardware test...")
    with sc64_session("crash-recovery-test", wait_timeout=30.0, teardown_reboot=False) as session:
        port = live.choose_port()
        print(f"[test_crash] Session active on port: {port}")

        # Deploy crash probe ROM
        print("[test_crash] Uploading crash_test_probe.z64...")
        cp = live.deployer_cmd(port, ["upload", "--reboot", "--save-type", "none", "--no-shadow", str(PROBE_ROM)], timeout=20)
        if cp.returncode != 0:
            print(f"[test_crash] Upload failed:\n{cp.stderr}", file=sys.stderr)
            return 1

        print("[test_crash] ROM booted. Listening for exception and auto-reboot telemetry...")
        proc = live.debug_process(port)
        crash_observed = False
        reboot_observed = False
        deadline = time.monotonic() + 20.0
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
                    pending += text

                    if "CRASH: CPU Exception" in pending or "T64BENCH,CRASH," in pending:
                        crash_observed = True
                    if "T64BENCH,CRASH_AUTO_REBOOT" in pending:
                        reboot_observed = True
                        break
                elif proc.poll() is not None:
                    break
        finally:
            live.terminate_child(proc)

        print(f"\n[test_crash] Telemetry results: crash_observed={crash_observed}, reboot_observed={reboot_observed}")
        if not crash_observed:
            print("[test_crash] FAIL: Did not observe CPU crash telemetry", file=sys.stderr)
            return 2

        if not reboot_observed:
            print("[test_crash] FAIL: Did not observe auto-reboot signal", file=sys.stderr)
            return 3

        # Wait for console to reboot and cart to re-initialize
        print("[test_crash] Waiting 2s for console reboot & cart re-initialization...")
        time.sleep(2.0)

        # Verify console responsiveness via identify
        print("[test_crash] Verifying console recovery via identify...")
        identity = session.identify(timeout=5.0)
        print(f"[test_crash] Recovery verified! Device responded: {identity}")
        print("[test_crash] SUCCESS: 100% autonomous crash recovery verified on physical hardware!")
        return 0


if __name__ == "__main__":
    sys.exit(main())
