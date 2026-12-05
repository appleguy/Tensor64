#!/usr/bin/env python3
"""CPU-only Ares functional run of the Pebble-25M RSP tile GEMV v3 ROM.

EMU evidence only: functional, never timing.  Aborts if a Vulkan/paraLLEl-RDP
path is selected.  Only the settings that boot on this Ares build are used
(Video/Driver=None stalls the guest, Audio/Driver=None is rejected).

The ROM is the demo built with PEBBLE_RSP=1 PEBBLE_EMU_LOG=1; it logs its
T64BENCH lines on the emulator ISViewer channel.  The run stops as soon as
prompt 1 has produced the requested number of tokens (the demo then continues
to the other prompts, which this tool does not need).

Run on the Studio:  flock /tmp/t64-ares.lock python3 run_ares_v3.py --rom ...
"""
from __future__ import annotations

import argparse
import hashlib
import os
import pty
from pathlib import Path
import subprocess
import threading
import time

ARES = Path(os.environ.get("T64_ARES", Path.home() / "T64-build/ares.app/Contents/MacOS/ares"))
HERE = Path(__file__).resolve().parent


def run(rom: Path, log: Path, timeout: float, stop_after_tokens: int = 0) -> dict:
    if not ARES.is_file():
        raise RuntimeError(f"Ares not installed: {ARES}")
    if not rom.is_file() or rom.stat().st_size < 65536:
        raise RuntimeError(f"ROM missing or short: {rom}")

    cmd = [
        str(ARES), "--system", "Nintendo 64", "--no-file-prompt",
        "--setting", "Video/Blocking=false",
        "--setting", "Input/Defocus=Block",
        "--setting", "Nintendo64/ExpansionPak=true",
        rom.name,
    ]
    env = os.environ.copy()
    env["VK_ICD_FILENAMES"] = "/dev/null"
    env["VK_DRIVER_FILES"] = "/dev/null"
    env["VK_LOADER_DRIVERS_SELECT"] = "none"
    digest = hashlib.sha256(rom.read_bytes()).hexdigest()
    status = "TIMEOUT"
    with log.open("w", encoding="utf-8") as out:
        out.write("ARES; EMU only; CPU-only Vulkan ICDs disabled\n")
        out.write("COMMAND=" + repr(cmd) + "\n")
        out.write("ROM_SHA256=" + digest + "\n")
        out.flush()
        mfd, sfd = pty.openpty()
        proc = subprocess.Popen(cmd, cwd=rom.parent, env=env, stdout=sfd,
                                stderr=sfd, stdin=subprocess.DEVNULL)
        os.close(sfd)

        def pump() -> None:
            while True:
                try:
                    chunk = os.read(mfd, 65536)
                except OSError:
                    break
                if not chunk:
                    break
                out.write(chunk.replace(b"\r\n", b"\n").decode(errors="replace"))
                out.flush()

        reader = threading.Thread(target=pump, daemon=True)
        reader.start()
        try:
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                time.sleep(0.1)
                content = log.read_text(errors="replace")
                if "Vulkan Enabled" in content or "paraLLEl-RDP" in content:
                    status = "GPU_PATH_SELECTED_ABORTED"
                    break
                if "T64BENCH,PEBBLE_RUN" in content:
                    status = "DONE_ALL"
                    break
                if stop_after_tokens and content.count("T64BENCH,PEBBLE_TOKEN,") >= stop_after_tokens:
                    status = f"DONE_TOKENS_{stop_after_tokens}"
                    break
                first = [ln for ln in content.splitlines()
                         if ln.startswith("T64BENCH,PEBBLE_PROMPT,prompt=1,")]
                if first and "tokens=0," not in first[-1]:
                    status = "DONE_PROMPT1"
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
            reader.join(timeout=5)

    content = log.read_text(errors="replace")
    lines = [ln for ln in content.splitlines()
             if ln.startswith("T64BENCH,") or ln.startswith("T64LIB,")]
    return {"status": status, "rom_sha256": digest, "lines": lines,
            "log": str(log)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rom", type=Path, default=HERE / "pebble_v3_emu.z64")
    ap.add_argument("--log", type=Path, default=HERE / "ares_v3.log")
    ap.add_argument("--timeout", type=float, default=600.0)
    ap.add_argument("--stop-after-tokens", type=int, default=0,
                    help="stop once this many PEBBLE_TOKEN lines are logged")
    args = ap.parse_args()
    res = run(args.rom, args.log, args.timeout, args.stop_after_tokens)
    for ln in res["lines"]:
        print(ln)
    print(f'ARES,status={res["status"]},rom_sha256={res["rom_sha256"]},'
          f'log={res["log"]}')
    return 0 if res["status"] in ("DONE_ALL", "DONE_PROMPT1",
                                  f"DONE_TOKENS_{args.stop_after_tokens}") else 1


if __name__ == "__main__":
    raise SystemExit(main())
