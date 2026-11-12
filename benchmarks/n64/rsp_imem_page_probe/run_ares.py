#!/usr/bin/env python3
"""Run local Ares to functionally verify rsp_imem_page_probe."""
from __future__ import annotations
import argparse
import hashlib
from pathlib import Path
import subprocess
import time

HERE = Path(__file__).resolve().parent
ARES = Path("/Applications/ares.app/Contents/MacOS/ares")


def run(timeout: float) -> None:
    if not ARES.is_file():
        raise RuntimeError(f"ares not installed: {ARES}")
    rom = HERE / "rsp_imem_page_probe.z64"
    if rom.stat().st_size < 65536:
        raise RuntimeError("ROM missing or short; run make all first")
    cmd = [
        str(ARES), "--system", "Nintendo 64", "--no-file-prompt",
        "--setting", "Audio/Driver=None",
        "--setting", "Video/Driver=Metal",
        "--setting", "Video/Blocking=false",
        "--setting", "Nintendo64/ExpansionPak=true",
        rom.name,
    ]
    log = HERE / "ares_run.log"
    status = "TIMEOUT"
    with log.open("w") as out:
        digest = hashlib.sha256(rom.read_bytes()).hexdigest()
        out.write("ARES FUNCTIONAL CHECK (b-rx1p.2): " + repr(cmd) + "\n")
        out.write("ROM_SHA256=" + digest + "\n")
        out.flush()
        proc = subprocess.Popen(cmd, cwd=HERE, stdout=out, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                time.sleep(0.5)
                content = log.read_text(errors="replace")
                if "T64IMEM,DONE,ok=1" in content:
                    status = "DONE_LINE"
                    break
                if "T64IMEM,DONE,ok=0" in content or "RSP CRASH" in content:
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
        out.write("\nARES_PROBE_STATUS=" + status + "\n")
    if status != "DONE_LINE":
        raise RuntimeError(f"Ares capture incomplete: {status}; see {log}")
    print(f"ARES_FUNCTIONAL_PASS log={log}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--timeout", type=float, default=60.0)
    args = parser.parse_args()
    run(args.timeout)
