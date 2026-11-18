#!/usr/bin/env python3
"""Run the bench ROM under Ares (emulator, not hardware) and save stdout to a log.

usage: run_ares.py LOG [--timeout S]
"""
import argparse, subprocess, time
from pathlib import Path
from tlut_table import parse

HERE = Path(__file__).resolve().parent
ARES = Path("/Applications/ares.app/Contents/MacOS/ares")
ROM = HERE / "rdp_tlut_dequant_probe.z64"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("log", type=Path)
    ap.add_argument("--timeout", type=float, default=120)
    a = ap.parse_args()
    cmd = [str(ARES), "--system", "Nintendo 64", "--no-file-prompt",
           "--setting", "Audio/Driver=None", "--setting", "Video/Driver=Metal",
           "--setting", "Video/Blocking=false", "--setting", "Nintendo64/ExpansionPak=true", ROM.name]
    with a.log.open("w") as f:
        p = subprocess.Popen(cmd, cwd=HERE, stdout=f, stderr=subprocess.STDOUT)
        t0 = time.time()
        try:
            while time.time() - t0 < a.timeout and "T64TLUT,END" not in a.log.read_text(errors="replace"):
                time.sleep(1)
        finally:
            p.terminate()
            try: p.wait(5)
            except subprocess.TimeoutExpired: p.kill()
    text = a.log.read_text(errors="replace")
    rows = parse(text)
    cases = {(r["mode"], r["fmt"]) for r in rows}
    raw_rows = [dict(field.split("=", 1) for field in line.split(",")[2:])
                for line in text.splitlines() if line.startswith("T64TLUT,RUN,")]
    expected = {("copy", "ci8"), ("copy", "ci4"), ("1cycle", "ci8"),
                ("1cycle", "ci4"), ("comb_tex_x_prim", "ci8")}
    passed = ("T64TLUT,END,errors=0,pass=1" in text and len(rows) == 5
              and cases == expected and all(r["exact"] for r in rows)
              and all(r.get("crc") == r.get("want_crc") and r.get("crc") is not None
                      and r.get("out0") != "00000000" for r in raw_rows))
    print("PASS" if passed else "FAIL: Ares exactness/incomplete", a.log)
    raise SystemExit(0 if passed else 1)


if __name__ == "__main__":
    main()
