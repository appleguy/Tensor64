#!/usr/bin/env python3
"""Resumable fetch of the Internet Archive TEXT derivatives listed in retro_fetch_list_v1.json (never scans/PDF), sha1-verified.
Usage: retro_ia_fetch_v1.py OUT_ROOT [--sleep 0.5]  -> OUT_ROOT/<identifier>/<filename>; prints IA_FETCH_DONE ok=N bad=M"""
import argparse, hashlib, json, subprocess, sys, time
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("out", type=Path); ap.add_argument("--sleep", type=float, default=0.5); a = ap.parse_args()
lst = json.loads((Path(__file__).parent / "retro_fetch_list_v1.json").read_text())["files"]
ok = bad = 0
for w in lst:
    if w.get("source") != "ia": continue
    if not (w["path"].endswith(("_djvu.txt", "_hocr.html", "_chocr.html.gz", "_hocr_searchtext.txt.gz", ".txt", ".txt.gz", ".html", ".html.gz"))):
        continue
    dest = a.out / w["identifier"] / w["path"]; dest.parent.mkdir(parents=True, exist_ok=True)
    def good(p): return p.is_file() and p.stat().st_size == int(w["size"]) and hashlib.sha1(p.read_bytes()).hexdigest() == w["sha1"]
    if good(dest): ok += 1; continue
    part = dest.with_name(dest.name + ".part")
    for t in range(4):
        r = subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error", "--retry", "3", "--continue-at", "-", "--output", str(part), w["download_url"]])
        if r.returncode == 0 and good(part): part.replace(dest); ok += 1; break
        part.unlink(missing_ok=True); time.sleep(5 * (t + 1))
    else:
        bad += 1; print("BAD", w["path"], flush=True)
    time.sleep(a.sleep)
print(f"IA_FETCH_DONE ok={ok} bad={bad}", flush=True)
