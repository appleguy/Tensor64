#!/usr/bin/env python3
"""CPU-only Ares functional run; abort if Vulkan/paraLLEl-RDP is selected."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from analyze_log import analyze

HERE = Path(__file__).resolve().parent
ARES = Path("/Applications/ares.app/Contents/MacOS/ares")
ROM = HERE / "rsp_multipos_i4_probe.z64"
LOG = HERE / "ares_run.log"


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
    # Do not allow the Vulkan loader to choose a hardware ICD for this run.
    env["VK_ICD_FILENAMES"] = "/dev/null"
    env["VK_DRIVER_FILES"] = "/dev/null"
    env["VK_LOADER_DRIVERS_SELECT"] = "none"
    digest = hashlib.sha256(ROM.read_bytes()).hexdigest()
    status = "TIMEOUT"
    with LOG.open("w", encoding="utf-8") as out:
        out.write("ARES v148; EMU only; CPU-only Vulkan ICDs disabled\n")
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
                if "T64MP,DONE,ok=1" in content:
                    status = "DONE_LINE"
                    break
                if "T64MP,DONE,ok=0" in content or "RSP CRASH" in content:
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
            out.write(f"\nARES_PROBE_STATUS={status}\n")

    if status != "DONE_LINE":
        raise RuntimeError(f"Ares CPU-only functional run incomplete: {status}; see {LOG}")
    result = analyze(LOG, rom=ROM, evidence="EMU")
    (HERE / "ares_analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    print(f"ARES_EMU_PASS samples={result['sample_count']} log={LOG}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--timeout", type=float, default=90.0)
    run(parser.parse_args().timeout)
