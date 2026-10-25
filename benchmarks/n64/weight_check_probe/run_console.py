#!/usr/bin/env python3
"""Opt-in, one-session physical SC64 runner for the weight-check probe. Default is DRY RUN (no IO).

Run from a guard-approved leased checkout with no lock holder or reservation. The capture file starts with the line
PHYSICAL-CONSOLE-CAPTURE; UNREVIEWED, which switches analyze_log.py to the physical label. No emulator log is labeled physical.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import select
import sys
import time

from analyze_log import analyze

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ROM = HERE / "weight_check_probe.z64"


def digest_rom(rom: Path) -> str:
    if not rom.is_file() or rom.stat().st_size < 65536:
        raise RuntimeError("missing/short ROM: build with make all before any console access")
    return hashlib.sha256(rom.read_bytes()).hexdigest()


def capture_lines(proc, fp, seconds: float) -> bool:
    """Read only this process's output; require DONE and let the caller tear down."""
    if proc.stdout is None:
        raise RuntimeError("debug child has no stdout")
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        ready, _, _ = select.select([proc.stdout.fileno()], [], [], 0.25)
        if not ready:
            if proc.poll() is not None:
                break
            continue
        line = proc.stdout.readline()
        if not line:
            if proc.poll() is not None:
                break
            continue
        fp.write(line)
        fp.flush()
        if line.strip() == "T64WC,DONE,ok=1,dom1_bad=0":
            return True
        if line.strip().startswith("T64WC,DONE,ok=0") or "CRASH" in line:
            raise RuntimeError("physical guest failed; raw log retained")
    return False


def run_physical(rom: Path, capture: Path, seconds: float, wait_lock: float) -> dict:
    # The shared supervisor checks repo cleanliness AGAIN as USB debug starts.
    # An untracked capture created inside the worktree would abort after upload.
    try:
        capture.expanduser().resolve().relative_to(ROOT.resolve())
    except ValueError:
        pass
    else:
        raise ValueError("physical capture must be outside the repository/worktree")
    # Imports and hardware operations intentionally inaccessible in default dry run.
    sys.path.insert(0, str(ROOT / "scripts"))
    import sc64_live
    from sc64_lock import sc64_session

    sc64_live.guard()  # Only a clean, approved checkout, BEFORE acquiring SC64 lock.
    sha = digest_rom(rom)
    if seconds <= 0 or seconds > 90:
        raise ValueError("capture seconds must be in (0,90]")
    capture.parent.mkdir(parents=True, exist_ok=True)
    with sc64_session("weight-check", wait_timeout=wait_lock,
                      hold_timeout=120, preflight_ping=True,
                      teardown_reboot=True) as session:
        # Upload + debug listener share one exclusive session; hardware is
        # automatically parked by sc64_session even on failure.
        port = sc64_live.choose_port()  # deployer URI (ftdi:// or serial://), not the bare /dev path
        cp = sc64_live.deployer_cmd(port,
            ["upload", "--reboot", "--save-type", "sram", "--no-shadow", str(rom)],
            timeout=30)
        if cp.returncode:
            raise RuntimeError(f"SC64 upload failed (rc={cp.returncode}): {cp.stderr[-500:]}")
        child = None
        try:
            with capture.open("w", encoding="utf-8") as fp:
                fp.write("PHYSICAL-CONSOLE-CAPTURE; UNREVIEWED\n")
                fp.write("ROM_SHA256=" + sha + "\n")
                fp.flush()
                child = sc64_live.debug_process(port)
                if not capture_lines(child, fp, seconds):
                    raise RuntimeError("missing T64WC,DONE within capture deadline")
        finally:
            sc64_live.terminate_child(child)  # Only process created above.
    # Out of the lock: parse the exact captured row order and oracle CRCs.
    try:
        result = analyze(capture)
    except ValueError as exc:  # fail closed, but keep the reason next to the raw capture
        capture.with_suffix(".analysis.error.txt").write_text(f"{exc}\n")
        raise
    out = capture.with_suffix(".analysis.json")
    out.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true",
                        help="explicitly perform physical run (requires hardware approval)")
    parser.add_argument("--capture", type=Path, default=None,
                        help="required with --execute; choose a path outside the checkout")
    parser.add_argument("--seconds", type=float, default=85)
    parser.add_argument("--wait-lock", type=float, default=300)
    args = parser.parse_args(argv)
    sha = digest_rom(ROM)
    if not args.execute:
        print("DRY_RUN_ONLY=1; NO_SC64_ACCESS")
        print(f"ROM={ROM} SHA256={sha}")
        print("After t64-codesign review and reservation, explicitly add --execute.")
        return 0
    if args.capture is None:
        parser.error("--execute requires an explicit --capture path outside the checkout")
    result = run_physical(ROM, args.capture, args.seconds, args.wait_lock)
    print(f"PHYSICAL_CAPTURE_UNREVIEWED cells={result['cells']} all_match={result['all_cells_match_prediction']}, "
          f"raw={args.capture}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
