#!/usr/bin/env python3
"""Opt-in, one-session physical SC64 runner; default performs no I/O."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import select
import subprocess
import sys
import time

from analyze_log import analyze

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ROM = HERE / "rsp_multipos_i4_probe.z64"


def digest_rom(rom: Path) -> str:
    if not rom.is_file() or rom.stat().st_size < 65536:
        raise RuntimeError("missing/short ROM; build with make all before console access")
    return hashlib.sha256(rom.read_bytes()).hexdigest()


def capture_lines(proc: subprocess.Popen[str], fp, seconds: float) -> bool:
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
        if line.strip() == "T64MP,DONE,ok=1":
            return True
        if line.strip() == "T64MP,DONE,ok=0" or "RSP CRASH" in line:
            raise RuntimeError("physical guest failed; raw capture retained")
    return False


def run_physical(rom: Path, capture: Path, seconds: float, wait_lock: float) -> dict:
    try:
        capture.expanduser().resolve().relative_to(ROOT.resolve())
    except ValueError:
        pass
    else:
        raise ValueError("physical raw capture must be outside the repository")
    if seconds <= 0 or seconds > 90:
        raise ValueError("capture seconds must be in (0, 90]")
    analysis_path = capture.with_suffix(".analysis.json")
    if capture.exists() or analysis_path.exists():
        raise FileExistsError(f"refusing to overwrite capture artifacts: {capture}")

    sys.path.insert(0, str(ROOT / "scripts"))
    import sc64_live
    from sc64_lock import sc64_session

    sc64_live.guard()
    sha = digest_rom(rom)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                          check=True, text=True, capture_output=True).stdout.strip()
    capture.parent.mkdir(parents=True, exist_ok=True)

    with sc64_session("rsp-multipos-i4", wait_timeout=wait_lock,
                      hold_timeout=240, preflight_ping=True,
                      teardown_reboot=True) as session:
        port = sc64_live.choose_port()
        upload = sc64_live.deployer_cmd(
            port,
            ["upload", "--reboot", "--save-type", "sram", "--no-shadow", str(rom)],
            timeout=30,
        )
        if upload.returncode:
            raise RuntimeError(f"SC64 upload failed (rc={upload.returncode}): {upload.stderr[-500:]}")
        child = None
        try:
            with capture.open("x", encoding="utf-8") as fp:
                fp.write("PHYS; physical SC64 capture; raw log retained\n")
                fp.write("ROM_SHA256=" + sha + "\n")
                fp.write("REPO_HEAD=" + head + "\n")
                fp.flush()
                child = sc64_live.debug_process(port)
                if not capture_lines(child, fp, seconds):
                    raise RuntimeError("missing T64MP,DONE within capture deadline")
        finally:
            sc64_live.terminate_child(child)

    result = analyze(capture, rom=rom, evidence="PHYS")
    with analysis_path.open("x", encoding="utf-8") as fp:
        fp.write(json.dumps(result, indent=2) + "\n")
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="perform the assigned physical console run")
    parser.add_argument("--capture", type=Path, help="required with --execute; outside the repository")
    parser.add_argument("--seconds", type=float, default=80)
    parser.add_argument("--wait-lock", type=float, default=300)
    args = parser.parse_args(argv)
    sha = digest_rom(ROM)
    if not args.execute:
        print("DRY_RUN_ONLY=1; NO_SC64_ACCESS")
        print(f"ROM={ROM} SHA256={sha}")
        return 0
    if args.capture is None:
        parser.error("--execute requires --capture outside the repository")
    result = run_physical(ROM, args.capture, args.seconds, args.wait_lock)
    print(f"PHYS_CAPTURE_PASS samples={result['sample_count']} raw={args.capture}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
