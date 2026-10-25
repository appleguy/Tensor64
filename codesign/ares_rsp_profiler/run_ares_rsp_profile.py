#!/usr/bin/env python3
"""Run one ROM in the T64-patched ares with the RSP profiler on (EMULATOR evidence, never the console).

Usage: run_ares_rsp_profile.py ROM OUTDIR --done REGEX [--timeout S]
Writes OUTDIR/{rom copy, guest.log, prof.pc.tsv, prof.runs.tsv, receipt.json}. ares build: third-party/ares branch
t64-rsp-profiler (patch ares_t64_rsp_profiler.patch here). The profiler forces the RSP interpreter; CPU stays recompiled.
"""
import argparse, hashlib, json, os, re, shutil, subprocess, sys, time
from pathlib import Path

ARES = Path("/Volumes/NVM/AI_Coding_Projects/third-party/ares/build_t64/desktop-ui/ares.app/Contents/MacOS/ares")

ap = argparse.ArgumentParser()
ap.add_argument("rom"); ap.add_argument("outdir")
ap.add_argument("--done", required=True, help="regex in the guest log that ends the run")
ap.add_argument("--timeout", type=float, default=600)
ap.add_argument("--ram-wait", type=float, default=0,
                help="after DONE, wait up to S seconds for a *.ram save file in OUTDIR that is not blank (EMU builds buffer T64BENCH into the save RAM)")
a = ap.parse_args()
out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
rom = out / Path(a.rom).name; shutil.copy2(a.rom, rom)
log = out / "guest.log"
env = dict(os.environ, T64_RSP_PROFILE=str(out / "prof"))
args = [str(ARES), "--system", "Nintendo 64", "--no-file-prompt", "--setting", "Audio/Driver=None",
        "--setting", "Video/Blocking=false", "--setting", "Input/Defocus=Block",
        "--setting", "Nintendo64/ExpansionPak=true", str(rom)]
t0 = time.time(); result = "TIMEOUT"
with log.open("wb") as f:
    p = subprocess.Popen(args, cwd=out, stdout=f, stderr=subprocess.STDOUT, env=env)
    try:
        while time.time() - t0 < a.timeout:
            time.sleep(1)
            if re.search(a.done, log.read_text(errors="replace")): result = "DONE"; break
            if p.poll() is not None: result = "EXITED"; break
        time.sleep(2)  # let the periodic dump settle; unload() dumps again on a clean quit
        t1 = time.time()
        while a.ram_wait and time.time() - t1 < a.ram_wait and p.poll() is None:
            if any(b"T64BENCH" in q.read_bytes() for q in out.glob("*.ram")): break
            time.sleep(1)
    finally:
        if p.poll() is None:
            p.terminate()
            try: p.wait(timeout=10)
            except subprocess.TimeoutExpired: p.kill(); p.wait(timeout=5)
sha = lambda q: hashlib.sha256(q.read_bytes()).hexdigest() if q.exists() else None
rec = {"label": "EMULATOR (ares a776c509 + t64-rsp-profiler)", "rom": a.rom, "rom_sha256": sha(rom), "result": result,
       "wall_s": round(time.time() - t0, 1), "ares_sha256": sha(ARES),
       "pc_tsv": sha(out / "prof.pc.tsv"), "runs_tsv": sha(out / "prof.runs.tsv")}
(out / "receipt.json").write_text(json.dumps(rec, indent=1) + "\n")
print(json.dumps(rec)); sys.exit(0 if result == "DONE" else 1)
