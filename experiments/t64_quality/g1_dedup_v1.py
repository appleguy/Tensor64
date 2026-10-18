#!/usr/bin/env python3
"""G1 stage B: cross-source MinHash-LSH near-dedup (14 bands x 8 rows, ~0.72 Jaccard) over screened JSONL.

Files are processed in the given priority order; a document is dropped when any band hash equals one from an
earlier-or-same-file earlier document. Writes final/<name>.jsonl (text,id,source_group only, family=general) and
final/dedup_counts.json. Usage: g1_dedup_v1.py SCREENED_DIR FINAL_DIR file1.jsonl file2.jsonl ...
"""
import hashlib, json, sys, time
from pathlib import Path
import numpy as np

def main():
    src, dst = Path(sys.argv[1]), Path(sys.argv[2]); files = sys.argv[3:]
    dst.mkdir(parents=True, exist_ok=True)
    sigs, owner = [], []
    for fi, name in enumerate(files):
        s = []
        with (src / name).open(encoding="utf8") as f:
            for l in f:
                s.append(json.loads(l)["sig"])
        sigs.append(np.array(s, dtype=np.uint64)); owner += [fi] * len(s)
        print("sigs", name, len(s), flush=True)
    S = np.concatenate(sigs); del sigs; n = len(S); owner = np.array(owner)
    dup = np.zeros(n, bool); canon = np.full(n, -1, np.int64)  # canon[i]: first doc sharing any band with i (for cluster ids)
    for b in range(S.shape[1]):
        u, first, inv = np.unique(S[:, b], return_index=True, return_inverse=True)
        mask = np.ones(n, bool); mask[first] = False
        dup |= mask
        rep = first[inv]  # first occurrence in this band for every doc
        m = mask & ((canon < 0) | (rep < canon)); canon[m] = rep[m]
    has_dups = np.zeros(n, bool); has_dups[canon[canon >= 0]] = True
    print("near-duplicates", int(dup.sum()), "of", n, flush=True)
    counts = {}; pos = 0
    for fi, name in enumerate(files):
        kept = dropped = chars = 0
        out = (dst / name).open("w", encoding="utf8")
        with (src / name).open(encoding="utf8") as f:
            for l in f:
                if dup[pos]: dropped += 1
                else:
                    r = json.loads(l); out.write(json.dumps({"text": r["text"], "id": r["id"], "source_group": r["source_group"], "meta": r.get("meta", {}), "pos": int(pos), "cluster": (int(pos) + 1) if has_dups[pos] else 0}, ensure_ascii=False) + "\n"); kept += 1; chars += r["n_chars"]
                pos += 1
        out.close(); counts[name] = {"kept": kept, "near_dup_dropped": dropped, "chars": chars}
    (dst / "dedup_counts.json").write_text(json.dumps({"method": "cluster id = global pre-dedup ordinal+1 of kept docs that had dropped near-duplicates; MinHash 112 perms (xxh64 5-word shingles), 14 bands x 8 rows, first occurrence kept", "total": int(n), "files": counts}, indent=1))
    print(json.dumps(counts, indent=1))
if __name__ == "__main__": main()
