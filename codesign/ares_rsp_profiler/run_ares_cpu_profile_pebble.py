#!/usr/bin/env python3
"""Run a Pebble-25M demo ROM in the T64-patched ares with the CPU PC sampler on (EMULATOR evidence only).

Usage: run_ares_cpu_profile_pebble.py ROM OUTDIR [--ares BIN] [--done REGEX] [--timeout S] [--rsp]

Adapted from run_ares_rsp_profile.py (same headless settings). Differences:
- the ares binary is taken from --ares, else ~/T64-build/ares-t64/BINARY_PATH.txt (out-of-tree build of
  third-party/ares branch t64-rsp-profiler, b21f5349), so no source-tree build is needed;
- T64_CPU_PROFILE=OUTDIR/cpu.tsv is set (T64_RSP_PROFILE only with --rsp, since it forces the RSP interpreter);
- ares stdout goes through a pty so guest lines arrive line-buffered;
- ares rewrites cpu.tsv cumulatively every 4096 samples (~4.1 M CPU cycles = ~44 ms guest), so the runner
  snapshots it whenever a new T64BENCH marker line appears in the guest log (snap/NNNN.tsv + snaps.jsonl).
  Differencing snapshots gives per-phase profiles (init / per prompt) and a guest-time stamp per marker
  (resolution ~44 ms guest + poll latency).
Writes OUTDIR/{rom copy, guest.log, cpu.tsv, snap/, snaps.jsonl, receipt.json}.
"""
import argparse, hashlib, json, os, pty, re, shutil, subprocess, sys, threading, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("rom"); ap.add_argument("outdir")
ap.add_argument("--ares", default=None)
ap.add_argument("--done", default=r"T64BENCH,PEBBLE_(DONE|FAIL)")
ap.add_argument("--timeout", type=float, default=7200)
ap.add_argument("--rsp", action="store_true", help="also set T64_RSP_PROFILE (forces RSP interpreter)")
ap.add_argument("--marker", default=r"T64BENCH,PEBBLE_(START|TOKEN|PROMPT|DONE|MEM)")
a = ap.parse_args()
ares = Path(a.ares or (Path.home() / "T64-build/ares-t64/BINARY_PATH.txt").read_text().strip())
out = Path(a.outdir).resolve(); out.mkdir(parents=True, exist_ok=True)
snapdir = out / "snap"; snapdir.mkdir(exist_ok=True)
rom = out / Path(a.rom).name; shutil.copy2(a.rom, rom)
log = out / "guest.log"; tsv = out / "cpu.tsv"
env = dict(os.environ, T64_CPU_PROFILE=str(tsv))
if a.rsp: env["T64_RSP_PROFILE"] = str(out / "rsp")
args = [str(ares), "--system", "Nintendo 64", "--no-file-prompt", "--setting", "Audio/Driver=None",
        "--setting", "Video/Blocking=false", "--setting", "Input/Defocus=Block",
        "--setting", "Nintendo64/ExpansionPak=true", str(rom)]
mrk = re.compile(a.marker); done = re.compile(a.done)
t0 = time.time(); result = "TIMEOUT"; nlines = 0; nsnap = 0
snaps = (out / "snaps.jsonl").open("w")

def poll():
    """Snapshot cpu.tsv for each new marker line; return True when DONE seen."""
    global nlines, nsnap
    lines = log.read_text(errors="replace").splitlines()
    hit_done = False
    new = [l for l in lines[nlines:] if mrk.search(l)]
    if len(lines) > nlines and lines[-1] and not log.read_text(errors="replace").endswith("\n"):
        lines = lines[:-1]  # incomplete last line; re-read next poll
        new = [l for l in lines[nlines:] if mrk.search(l)]
    if new and tsv.exists():
        hdr = {}
        for l in tsv.read_text().splitlines()[:4]:
            p = l[1:].strip().split("\t")
            if len(p) == 2: hdr[p[0]] = int(p[1])
        dst = snapdir / f"{nsnap:04d}.tsv"; shutil.copy2(tsv, dst)
        snaps.write(json.dumps({"snap": dst.name, "wall_s": round(time.time() - t0, 2),
                                "total_cpu_cycles": hdr.get("total_cpu_cycles"), "markers": new}) + "\n")
        snaps.flush(); nsnap += 1
    for l in lines[nlines:]:
        if done.search(l): hit_done = True
    nlines = len(lines)
    return hit_done

# ares' stdout is block-buffered into a plain file (4 KiB chunks), which would delay the marker snapshots;
# a pty makes it line-buffered. A reader thread copies the pty to guest.log.
mfd, sfd = pty.openpty()
with log.open("wb") as f:
    p = subprocess.Popen(args, cwd=out, stdout=sfd, stderr=sfd, stdin=subprocess.DEVNULL, env=env)
    os.close(sfd)
    def pump():
        while True:
            try: b = os.read(mfd, 65536)
            except OSError: break
            if not b: break
            f.write(b.replace(b"\r\n", b"\n")); f.flush()
    th = threading.Thread(target=pump, daemon=True); th.start()
    try:
        while time.time() - t0 < a.timeout:
            time.sleep(0.2)
            if poll(): result = "DONE"; break
            if p.poll() is not None: result = "EXITED"; break
        time.sleep(3)  # let one more periodic dump land (post-DONE idle only)
        poll()
    finally:
        if p.poll() is None:
            p.terminate()
            try: p.wait(timeout=10)
            except subprocess.TimeoutExpired: p.kill(); p.wait(timeout=5)
        th.join(timeout=5)
snaps.close()
sha = lambda q: hashlib.sha256(q.read_bytes()).hexdigest() if q.exists() else None
rec = {"label": "EMULATOR (ares t64-rsp-profiler b21f5349, out-of-tree build; T64_CPU_PROFILE)", "rom": a.rom,
       "rom_sha256": sha(rom), "result": result, "wall_s": round(time.time() - t0, 1), "ares": str(ares),
       "ares_sha256": sha(ares), "cpu_tsv": sha(tsv), "guest_log": sha(log), "snapshots": nsnap}
(out / "receipt.json").write_text(json.dumps(rec, indent=1) + "\n")
print(json.dumps(rec)); sys.exit(0 if result == "DONE" else 1)
