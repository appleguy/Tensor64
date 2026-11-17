#!/usr/bin/env python3
"""Headless CPU-only Ares run of cpu_data_path_probe.z64 (EMU evidence only).

Aborts if Vulkan/paraLLEl-RDP is selected (no GPU use). Writes ares_run.log,
ares_analysis.json and ares_analysis.md next to this script; pass --copy-to
DIR to also preserve the log and analysis in a results directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from analyze_log import analyze, markdown

HERE = Path(__file__).resolve().parent
ARES = Path("/Applications/ares.app/Contents/MacOS/ares")
ROM = HERE / "cpu_data_path_probe.z64"
LOG = HERE / "ares_run.log"


def run(timeout: float) -> dict:
    if not ARES.is_file():
        raise RuntimeError(f"Ares not installed: {ARES}")
    if not ROM.is_file() or ROM.stat().st_size < 0x400000:
        raise RuntimeError("ROM missing or lacks the 2 MiB payload; run make first")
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
        out.write("ARES EMU only; CPU-only, Vulkan ICDs disabled\n")
        out.write("COMMAND=" + repr(cmd) + "\n")
        out.write("ROM_SHA256=" + digest + "\n")
        out.flush()
        proc = subprocess.Popen(cmd, cwd=HERE, env=env, stdout=out, stderr=subprocess.STDOUT)
        t0 = time.monotonic()
        try:
            while time.monotonic() - t0 < timeout:
                time.sleep(0.25)
                content = LOG.read_text(errors="replace")
                if "Vulkan Enabled" in content or "paraLLEl-RDP" in content:
                    status = "GPU_PATH_SELECTED_ABORTED"
                    break
                if "T64CPU,DONE," in content:
                    status = "DONE_LINE"
                    break
                if "RSP CRASH" in content or "T64BENCH,CRASH" in content:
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
            out.write(f"\nARES_PROBE_STATUS={status} wall_s={time.monotonic() - t0:.1f}\n")
    if status != "DONE_LINE":
        raise RuntimeError(f"Ares run incomplete: {status}; see {LOG}")
    res = analyze(LOG, "EMU", ROM)
    (HERE / "ares_analysis.json").write_text(json.dumps(res, indent=2) + "\n")
    (HERE / "ares_analysis.md").write_text(markdown(res, "EMU"))
    print(f"ARES_EMU_DONE samples={res['sample_count']} done={res['done']} log={LOG}")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeout", type=float, default=900.0)
    ap.add_argument("--copy-to", type=Path)
    a = ap.parse_args()
    run(a.timeout)
    if a.copy_to:
        a.copy_to.mkdir(parents=True, exist_ok=True)
        for name in ("ares_run.log", "ares_analysis.json", "ares_analysis.md", "cpu_data_path_probe.z64"):
            shutil.copyfile(HERE / name, a.copy_to / name)
