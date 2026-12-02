#!/usr/bin/env python3
"""CPU-only Ares functional run of the Pebble-25M RSP tile GEMV v2 ROM.

EMU evidence only: functional, never timing.  Aborts if a Vulkan/paraLLEl-RDP
path is selected.
"""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import time

HERE = Path(__file__).resolve().parent
ARES = Path("/Applications/ares.app/Contents/MacOS/ares")
ROM = HERE / "pebble_v2_ares.z64"
LOG = HERE / "ares_v2.log"


def run(timeout: float) -> dict:
    if not ARES.is_file():
        raise RuntimeError(f"Ares not installed: {ARES}")
    if not ROM.is_file() or ROM.stat().st_size < 65536:
        raise RuntimeError("ROM missing or suspiciously short; build with make all first")

    cmd = [
        str(ARES), "--system", "Nintendo 64", "--no-file-prompt",
        "--setting", "Audio/Driver=None",
        "--setting", "Video/Driver=None",
        "--setting", "Video/Blocking=false",
        "--setting", "Video/ThreadedRenderer=false",
        "--setting", "Nintendo64/DisableVideoInterfaceProcessing=true",
        "--setting", "Nintendo64/ExpansionPak=true",
        ROM.name,
    ]
    env = os.environ.copy()
    env["VK_ICD_FILENAMES"] = "/dev/null"
    env["VK_DRIVER_FILES"] = "/dev/null"
    env["VK_LOADER_DRIVERS_SELECT"] = "none"
    digest = hashlib.sha256(ROM.read_bytes()).hexdigest()
    status = "TIMEOUT"
    with LOG.open("w", encoding="utf-8") as out:
        out.write("ARES; EMU only; CPU-only Vulkan ICDs disabled\n")
        out.write("COMMAND=" + repr(cmd) + "\n")
        out.write("ROM_SHA256=" + digest + "\n")
        out.flush()
        proc = subprocess.Popen(cmd, cwd=HERE, env=env, stdout=out, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                time.sleep(0.1)
                content = LOG.read_text(errors="replace")
                if "Vulkan Enabled" in content or "paraLLEl-RDP" in content:
                    status = "GPU_PATH_SELECTED_ABORTED"
                    break
                if "T64PB,DONE,ok=" in content:
                    status = "DONE_LINE"
                    break
                if "T64BENCH,CRASH" in content:
                    status = "CRASH"
                    break
                if proc.poll() is not None:
                    status = "EXITED"
                    break
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()

    content = LOG.read_text(errors="replace")
    lines = [ln for ln in content.splitlines() if ln.startswith("T64PB,")]
    ok = any("T64PB,DONE,ok=1" in ln for ln in lines)
    return {"status": status, "rom_sha256": digest, "ok": ok,
            "lines": lines, "log": str(LOG)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeout", type=float, default=120.0)
    args = ap.parse_args()
    res = run(args.timeout)
    for ln in res["lines"]:
        print(ln)
    print(f'ARES,status={res["status"]},ok={1 if res["ok"] else 0},'
          f'rom_sha256={res["rom_sha256"]},log={res["log"]}')
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
