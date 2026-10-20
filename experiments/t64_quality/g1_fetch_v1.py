#!/usr/bin/env python3
"""Resumable pinned download of the G1 shard list (revision + LFS SHA256 pinned). Usage: g1_fetch_v1.py ROOT [--min-free-gib 200]"""
import argparse, hashlib, json, shutil, subprocess, sys
from pathlib import Path
def sha(p):
    h = hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""): h.update(b)
    return h.hexdigest()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("root", type=Path); ap.add_argument("--list", default="g1_fetch_list_v1.json"); ap.add_argument("--min-free-gib", type=float, default=200)
    a = ap.parse_args()
    lst = json.loads((Path(a.list) if Path(a.list).is_absolute() else Path(__file__).parent / a.list).read_text())["files"]
    for w in lst: w["size"] = int(w["size"])
    for w in lst:
        dest = a.root / w["name"] / (Path(w["path"]).name if w["name"] != "common_corpus" else str(Path(w["path"]).parent.name + "__" + Path(w["path"]).name))  # common_corpus reuses basenames across folders
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.is_file() and dest.stat().st_size == w["size"] and sha(dest) == w["sha256"]:
            print("OK", dest, flush=True); continue
        if shutil.disk_usage(a.root).free < w["size"] + a.min_free_gib * 2**30: sys.exit("free-space floor")
        part = dest.with_name(dest.name + ".part")
        url = f"https://huggingface.co/datasets/{w['repo']}/resolve/{w['rev']}/{w['path']}"
        subprocess.run(["curl", "--fail", "--location", "--silent", "--show-error", "--retry", "4", "--retry-delay", "3", "--continue-at", "-", "--output", str(part), url], check=True)
        if part.stat().st_size != w["size"] or sha(part) != w["sha256"]: sys.exit("SHA/size mismatch " + str(part))
        part.replace(dest); print("FETCHED", dest, flush=True)
if __name__ == "__main__": main()
