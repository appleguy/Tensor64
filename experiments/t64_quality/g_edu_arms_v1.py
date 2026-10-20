#!/usr/bin/env python3
"""Matched proxy-arm builder: sample ~TARGET tokens (frozen 8K tokenizer) from one screened DCLM-Edu shard file with a seeded
hash order, then write a final-like jsonl (+pos, cluster=0, dedup_counts.json) that g2_build_root_v1.py can consume.
Usage: g_edu_arms_v1.py SCREENED.jsonl OUT_FINAL_DIR NAME TOKENIZER_DIR [--target 200000000] [--seed 1996]
Same code, seed and target for both arms; selection is by sha256(seed|id) order, no dedup (proxy)."""
import argparse, hashlib, json, sys
from pathlib import Path
from tokenizers import Tokenizer
ap = argparse.ArgumentParser(); ap.add_argument("src", type=Path); ap.add_argument("out", type=Path); ap.add_argument("name"); ap.add_argument("tok", type=Path)
ap.add_argument("--target", type=int, default=200_000_000); ap.add_argument("--seed", default="1996")
a = ap.parse_args()
t = Tokenizer.from_file(str(a.tok / "tokenizer.json"))
rows = []
with a.src.open(encoding="utf8") as f:
    for l in f:
        r = json.loads(l); r.pop("sig", None); r["_k"] = hashlib.sha256((a.seed + "|" + r["id"]).encode()).hexdigest(); rows.append(r)
rows.sort(key=lambda r: r["_k"])
sel, tot = [], 0
for i in range(0, len(rows), 4000):
    chunk = rows[i:i + 4000]
    enc = t.encode_batch([r["text"] for r in chunk], add_special_tokens=False)
    for r, e in zip(chunk, enc):
        sel.append(r); tot += len(e.ids) + 1
        if tot >= a.target: break
    if tot >= a.target: break
a.out.mkdir(parents=True, exist_ok=True)
with (a.out / f"{a.name}.jsonl").open("w", encoding="utf8") as o:
    for pos, r in enumerate(sel):
        r.pop("_k"); r["pos"] = pos; r["cluster"] = 0; r.pop("n_chars", None)
        o.write(json.dumps(r, ensure_ascii=False) + "\n")
(a.out / "dedup_counts.json").write_text(json.dumps({"total": len(sel), "kept": len(sel), "note": "proxy arm, no dedup", "tokens_incl_eos": tot}))
print(json.dumps({"name": a.name, "docs": len(sel), "tokens_incl_eos": tot, "pool_docs": len(rows)}))
