#!/usr/bin/env python3
"""Standalone CLI utility to acquire SC64 lock, issue an AUX console reboot, and verify recovery.

Ensures the Nintendo 64 / SummerCart64 console is cleanly quiesced and responsive
without requiring a physical reset button press.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from sc64_lock import SC64DeviceError, SC64LockError, park_console, sc64_session


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Acquire SC64 lock, issue AUX reboot, and verify console recovery."
    )
    parser.add_argument(
        "--wait-timeout",
        type=float,
        default=30.0,
        help="Seconds to wait for the SC64 supervisor lock if held (default: 30.0)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=5.0,
        help="Timeout in seconds for reboot and verification commands (default: 5.0)",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.75,
        help="Seconds to sleep after reboot command before verifying recovery (default: 0.75)",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=3,
        help="Number of verification attempts after reboot (default: 3)",
    )
    parser.add_argument(
        "--no-park",
        action="store_true",
        help="Keep the legacy AUX reboot without uploading the idle ROM",
    )
    parser.add_argument(
        "-q", "--quiet",
        action="store_true",
        help="Suppress informational output",
    )
    args = parser.parse_args()

    def log(msg: str) -> None:
        if not args.quiet:
            print(msg, file=sys.stderr, flush=True)

    log(f"[sc64_console_reset] Acquiring SC64 lock (wait_timeout={args.wait_timeout}s)...")
    try:
        # Preflight ping is enabled to check current state, teardown_reboot=False because we explicitly issue reboot
        with sc64_session(
            "console-reset",
            wait_timeout=args.wait_timeout,
            hold_timeout=args.timeout * (args.retries + 2) + 30.0,
            preflight_ping=False,
            teardown_reboot=False,
        ) as session:
            log(f"[sc64_console_reset] Lock acquired. Target port: {session.port}")

            # Send AUX reboot command
            log(f"[sc64_console_reset] Sending AUX reboot command (timeout={args.timeout}s)...")
            reboot_ok = session.reboot(timeout=args.timeout)
            if not reboot_ok:
                log("[sc64_console_reset] Warning: AUX reboot returned non-zero exit or timed out. Proceeding to recovery check.")

            if args.delay > 0:
                time.sleep(args.delay)

            # Verify recovery: try identify / ping
            log(f"[sc64_console_reset] Verifying console recovery ({args.retries} attempts)...")
            recovered = False
            last_err = ""
            for attempt in range(1, args.retries + 1):
                try:
                    identity = session.identify(timeout=args.timeout)
                    log(f"[sc64_console_reset] Console responsive! Identify: {identity}")
                    recovered = True
                    break
                except Exception as exc:
                    last_err = str(exc)
                    log(f"[sc64_console_reset] Attempt {attempt}/{args.retries} failed: {exc}")
                    if attempt < args.retries:
                        time.sleep(1.0)

            if not recovered:
                # Also try AUX ping as a fallback
                log("[sc64_console_reset] Checking AUX ping as fallback...")
                if session.ping(timeout=args.timeout):
                    log("[sc64_console_reset] AUX ping succeeded! Guest is active.")
                    recovered = True

            if not recovered:
                print(f"[sc64_console_reset] ERROR: Failed to verify console recovery after reboot: {last_err}", file=sys.stderr)
                return 1

            if not args.no_park and os.environ.get("T64_SC64_TEARDOWN_PARK", "1") != "0":
                log("[sc64_console_reset] Uploading the pinned idle ROM...")
                park_console(session.port)

            print("[sc64_console_reset] SUCCESS: Console reset and verified responsive.")
            return 0

    except SC64LockError as exc:
        print(f"[sc64_console_reset] Lock error: {exc}", file=sys.stderr)
        return 2
    except SC64DeviceError as exc:
        print(f"[sc64_console_reset] Device error: {exc}", file=sys.stderr)
        return 3
    except Exception as exc:
        print(f"[sc64_console_reset] Unexpected error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
