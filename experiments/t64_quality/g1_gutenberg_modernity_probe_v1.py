#!/usr/bin/env python3
"""Probe a modernity filter on PG-19 (Project Gutenberg pre-1919 books, Apache-2.0 dataset licence, public-domain texts).
Samples N random train books, scores archaic-word rate + publication year, writes stats JSON and a private excerpts file.
Usage: g1_gutenberg_modernity_probe_v1.py OUT_DIR [N=300]"""
import csv, io, json, random, re, sys, urllib.request
from pathlib import Path
BASE = "https://storage.googleapis.com/deepmind-gutenberg/"
ARCH = re.compile(r"\b(?:thou|thee|thy|thine|hath|doth|dost|hast|wilt|shalt|art thou|ye|whilst|shewn?|shew|'tis|'twas|'twere|unto|whence|whither|hither|thither|wherefore|ere|nay|oft|methinks|forsooth|betwixt|anon|prithee|o'er|e'er|ne'er|perchance|albeit|verily|yea|whereof|thereof|wherein|aught|naught|saith|spake|hearkened?)\b|to-(?:day|morrow|night)|\b\w+eth\b", re.I)
W = re.compile(r"[A-Za-z']+")
def get(u): return urllib.request.urlopen(u, timeout=60).read()
def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True); n = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    meta = list(csv.reader(io.StringIO(get(BASE + "metadata.csv").decode("utf8"))))
    ids = [l.split("/")[1][:-4] for l in get("https://huggingface.co/datasets/deepmind/pg19/raw/main/data/train_files.txt").decode().split()]
    year = {r[0]: r[2] for r in meta if len(r) >= 3}; title = {r[0]: r[1] for r in meta if len(r) >= 3}
    random.Random(1996).shuffle(ids); rows = []
    for bid in ids[:n]:
        try: t = get(f"{BASE}train/{bid}.txt").decode("utf8", "replace")
        except Exception: continue
        w = W.findall(t); a = len(ARCH.findall(t)); rate = 1000 * a / max(1, len(w))
        y = int(year.get(bid) or 0) if str(year.get(bid) or "").isdigit() else 0
        rows.append(dict(id=bid, title=title.get(bid, ""), year=y, words=len(w), archaic_per_1k=round(rate, 2)))
    (out / "probe_rows.json").write_text(json.dumps(rows, indent=1))
    json.dump(dict(n=len(rows), total_pg19_books=len(ids)), open(out / "probe_n.json", "w"))
if __name__ == "__main__": main()
