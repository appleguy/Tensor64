#!/usr/bin/env python3
"""CPU-only Ares launcher, adapted from scripts/check_cdb3_ares.py.
No console access. Keeps only the emulator process it started.
"""
import argparse
import errno
import fcntl
import hashlib
import os
import pty
import selectors
import subprocess
import time
from pathlib import Path


def run_ares(rom: Path, ares: Path, log: Path, timeout: float, protocol: str = "core") -> None:
    terminal = {"core": "CEIL,DONE,v=1,ok=", "panel": "PANEL,DONE,2,", "cache": "PANEL,DONE,3,",
                "pib": "PIB,DONE,1,", "decoder": "LDEC,DONE,1,", "boot": "LBOOT,DONE,1,", "gqa": "GQAX,DONE,1,", "w4": "WFOUR,DONE,1,"}[protocol]
    # The next field is success. Keep protocol version separate from that bit.
    endings = tuple(f"WFOUR,DONE,{v}," for v in range(1, 12)) if protocol == "w4" else (terminal,)
    successes = tuple(s + "1," for s in endings)
    failures = ("ERROR,", "T64BENCH,CRASH") + tuple(s + "0" for s in endings)
    # Process stdout is streamed to the log. Completion comes from the guest's
    # success/error line, never from creation of an output file.
    env = dict(os.environ, VK_ICD_FILENAMES="/dev/null", VK_DRIVER_FILES="/dev/null",
               VK_LOADER_DRIVERS_SELECT="none")
    argv = [str(ares), "--system", "Nintendo 64", "--no-file-prompt",
            "--setting", "Video/Blocking=false", "--setting", "Input/Defocus=Block",
            "--setting", "Nintendo64/ExpansionPak=true", rom.name]
    state = "Ares timed out without a terminal guest record"
    with open("/tmp/t64-ares.lock", "a") as lock, log.open("w") as evidence:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        evidence.write("EMU Ares, Vulkan ICDs disabled\n")
        evidence.write(f"COMMAND={argv!r}\n")
        evidence.write(f"ARES_SHA256={sha256(ares)}\n")
        evidence.write(f"ROM_SHA256={sha256(rom)}\n")
        master, slave = pty.openpty()
        try:
            proc = subprocess.Popen(argv, cwd=rom.parent, env=env, stdin=subprocess.DEVNULL,
                                    stdout=slave, stderr=slave)
        finally:
            os.close(slave)
        try:
            deadline = time.monotonic() + timeout
            pending = b""
            with selectors.DefaultSelector() as selector:
                selector.register(master, selectors.EVENT_READ)
                while deadline > time.monotonic():
                    if not selector.select(min(1, max(0, deadline - time.monotonic()))):
                        if proc.poll() is not None:
                            state = f"Ares exited ({proc.returncode}) before guest success"
                            break
                        continue
                    try:
                        chunk = os.read(master, 65536)
                    except OSError as exc:
                        if exc.errno != errno.EIO:
                            raise
                        chunk = b""
                    if not chunk:
                        state = "Ares output closed before guest success"
                        break
                    pending += chunk
                    lines = pending.split(b"\n")
                    pending = lines.pop()
                    for data in lines:
                        ln = data.decode(errors="replace").rstrip("\r")
                        evidence.write(ln + "\n")
                        if "Vulkan Enabled" in ln or "paraLLEl-RDP" in ln:
                            state = "Ares selected the GPU path"
                        elif ln.startswith(failures):
                            state = "Guest failure: " + ln
                        elif ln.startswith(successes):
                            state = "passed"
                        else:
                            continue
                        break
                    evidence.flush()
                    if state != "Ares timed out without a terminal guest record":
                        break
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
            os.close(master)
    if state != "passed":
        raise RuntimeError(f"{state}. See {log}")


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rom", type=Path)
    p.add_argument("log", type=Path)
    p.add_argument("--ares", type=Path, default=Path("/Applications/ares.app/Contents/MacOS/ares"))
    p.add_argument("--timeout", default=120, type=float)
    p.add_argument("--protocol", choices=("core", "panel", "cache", "w4", "gqa", "boot", "decoder", "pib"), default="core")
    a = p.parse_args()
    run_ares(a.rom.resolve(), a.ares, a.log.resolve(), a.timeout, a.protocol)


if __name__ == "__main__":
    main()
