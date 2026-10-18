#!/usr/bin/env python3
"""Build the stratified LLM labeling set (excerpts <= ~512 tokens) from screened JSONL, seeded and reproducible.
Usage: g1_label_set_v1.py SCREENED_DIR OUT.jsonl N [--seed 1996]. Equal quota per screened file (source/shard stratum),
random doc, random paragraph-aligned window of <= 2000 chars. Writes {key,file,id,source,persona_marker,text}."""
import argparse, glob, json, random, re
from pathlib import Path
def window(t, rng, n=2000):
    if len(t) <= n: return t
    paras = t.split("\n\n"); starts = [0]
    for p in paras[:-1]: starts.append(starts[-1] + len(p) + 2)
    s = rng.choice(starts[: max(1, len(starts) - 1)]); w = t[s:s + n]
    cut = w.rfind("\n\n"); return (w[:cut] if cut > n // 2 else w).strip()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("dir", type=Path); ap.add_argument("out", type=Path); ap.add_argument("n", type=int); ap.add_argument("--seed", type=int, default=1996)
    a = ap.parse_args(); rng = random.Random(a.seed)
    files = sorted(x for x in glob.glob(str(a.dir / "*.jsonl")) if "dedup_counts" not in x)
    per = max(1, a.n // len(files)); out = a.out.open("w", encoding="utf8"); k = 0
    for f in files:
        keep = []  # reservoir over line numbers, then re-read
        picks = set(); total = sum(1 for _ in open(f, encoding="utf8"))
        picks = set(rng.sample(range(total), min(per, total)))
        with open(f, encoding="utf8") as fh:
            for i, l in enumerate(fh):
                if i in picks:
                    r = json.loads(l); m = r.get("meta", {})
                    out.write(json.dumps({"key": f"L{k:06d}", "file": Path(f).name, "id": r["id"], "source": r["id"].split(":")[0], "persona_marker": m.get("persona_marker"), "text": window(r["text"], rng)}, ensure_ascii=False) + "\n"); k += 1
    out.close(); print("wrote", k, "excerpts from", len(files), "files")
if __name__ == "__main__": main()
