#!/usr/bin/env python3
"""CPU-only Ares functional run of the rsplib test ROM.

Run on the Studio: over ssh on mac.local, Ares is refused by the sandbox and
aborts.  EMU evidence only: functional, never timing.  Aborts if a Vulkan/paraLLEl-RDP
path is selected.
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

HERE = Path(__file__).resolve().parent
# Studio keeps a headless-capable copy under ~/T64-build; T64_ARES overrides.
_LOCAL = Path.home() / "T64-build/ares.app/Contents/MacOS/ares"
ARES = Path(os.environ.get("T64_ARES") or
            (_LOCAL if _LOCAL.is_file() else "/Applications/ares.app/Contents/MacOS/ares"))
ROM = HERE / "rsplib_test.z64"
LOG = HERE / "ares_rsplib.log"


def run(timeout: float) -> dict:
    if not ARES.is_file():
        raise RuntimeError(f"Ares not installed: {ARES}")
    if not ROM.is_file() or ROM.stat().st_size < 65536:
        raise RuntimeError("ROM missing or suspiciously short; build with make all first")

    # Only these settings are known to work: with Video/Driver=None the guest
    # stalls after load, and Audio/Driver=None is rejected by this ares build.
    cmd = [
        str(ARES), "--system", "Nintendo 64", "--no-file-prompt",
        "--setting", "Video/Blocking=false",
        "--setting", "Input/Defocus=Block",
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
        # A plain file leaves ares' stdout block-buffered, so a short guest log
        # never appears before the timeout.  A pty keeps it line-buffered.
        mfd, sfd = pty.openpty()
        proc = subprocess.Popen(cmd, cwd=HERE, env=env, stdout=sfd, stderr=sfd,
                                stdin=subprocess.DEVNULL)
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
                content = LOG.read_text(errors="replace")
                if "Vulkan Enabled" in content or "paraLLEl-RDP" in content:
                    status = "GPU_PATH_SELECTED_ABORTED"
                    break
                if "T64LIB,DONE,ok=" in content:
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
            reader.join(timeout=5)

    content = LOG.read_text(errors="replace")
    lines = [ln for ln in content.splitlines() if ln.startswith("T64LIB,")]
    ok = any("T64LIB,DONE,ok=1" in ln for ln in lines)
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
