#!/usr/bin/env python3
"""Run only the locally spawned Ares process; never touch SC64 or other Ares PIDs."""
from __future__ import annotations
import argparse
import hashlib
from pathlib import Path
import subprocess
import time

HERE = Path(__file__).resolve().parent
ARES = Path("/Applications/ares.app/Contents/MacOS/ares")


def run(timeout: float, rom: Path, log: Path) -> None:
    if not ARES.is_file():
        raise RuntimeError(f"ares not installed: {ARES}")
    rom = rom.resolve()
    log = log.resolve()
    if rom.stat().st_size < 65536:
        raise RuntimeError("ROM missing or suspiciously short; run make all first")
    cmd = [
        str(ARES), "--system", "Nintendo 64", "--no-file-prompt",
        "--setting", "Audio/Driver=None",
        "--setting", "Video/Driver=Metal",
        "--setting", "Video/Blocking=false",
        "--setting", "Nintendo64/ExpansionPak=true",
        str(rom),
    ]
    status = "TIMEOUT"
    with log.open("w") as out:
        digest = hashlib.sha256(rom.read_bytes()).hexdigest()
        out.write("ARES v148; EMULATOR ONLY (not physical): " + repr(cmd) + "\n")
        out.write("ROM_SHA256=" + digest + "\n")
        out.flush()
        proc = subprocess.Popen(cmd, cwd=HERE, stdout=out,
                                stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                time.sleep(0.5)
                content = log.read_text(errors="replace")
                if "T64IRQ,DONE,ok=1" in content:
                    status = "DONE_LINE"
                    break
                if "T64IRQ,DONE,ok=0" in content or "RSP CRASH" in content:
                    status = "GUEST_FAILURE"
                    break
                if proc.poll() is not None:
                    status = f"EXIT_{proc.returncode}"
                    break
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        out.write("\nARES_PROBE_STATUS=" + status + " (EMULATOR only)\n")
    if status != "DONE_LINE":
        raise RuntimeError(f"Ares capture incomplete: {status}; see {log}")
    print(f"ARES_EMULATOR_PASS log={log}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--rom", type=Path, default=HERE / "probe0.z64")
    parser.add_argument("--log", type=Path, default=HERE / "ares_run.log")
    args = parser.parse_args()
    run(args.timeout, args.rom, args.log)
