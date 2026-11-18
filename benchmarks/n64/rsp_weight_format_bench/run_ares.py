#!/usr/bin/env python3
"""Run the bench ROM under Ares (emulator, not hardware) and save stdout to a log.

usage: run_ares.py LOG [--timeout S]
"""
import argparse, subprocess, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARES = Path("/Applications/ares.app/Contents/MacOS/ares")
ROM = HERE / "rsp_weight_format_bench.z64"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log", type=Path)
    ap.add_argument("--timeout", type=float, default=240)
    a = ap.parse_args()
    cmd = [str(ARES), "--system", "Nintendo 64", "--no-file-prompt",
           "--setting", "Audio/Driver=None", "--setting", "Video/Driver=Metal",
           "--setting", "Video/Blocking=false", "--setting", "Nintendo64/ExpansionPak=true", ROM.name]
    with a.log.open("w") as f:
        p = subprocess.Popen(cmd, cwd=HERE, stdout=f, stderr=subprocess.STDOUT)
        t0 = time.time()
        try:
            while time.time() - t0 < a.timeout and "T64BENCH,END" not in a.log.read_text(errors="replace"):
                time.sleep(1)
        finally:
            p.terminate()
            try: p.wait(5)
            except subprocess.TimeoutExpired: p.kill()
    done = "T64BENCH,END" in a.log.read_text(errors="replace")
    print("done" if done else "timeout", a.log)
    raise SystemExit(0 if done else 1)


if __name__ == "__main__":
    main()
