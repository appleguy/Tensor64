#!/usr/bin/env python3
"""Unblind one reader's fixed95 ratings and compare sqqwen vs sqnemo (descriptive, paired over questions).

Per dimension: share of good ratings (responsive yes, coherent yes, repetition no) per arm, averaged over
seeds, and a paired bootstrap over questions of mean(nemo - qwen). Unclear counts as not good. Prints counts only.
  reader_analysis.py PACKET_DIR READER.jsonl
"""
import json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

GOOD = {"responsiveness": "yes", "coherence": "yes", "repetition": "no"}


def main():
    d, rf = Path(sys.argv[1]), Path(sys.argv[2])
    key = {r["item_id"]: r for r in map(json.loads, (d / "key/mapping.jsonl").read_text().splitlines())}
    rat = {r["item_id"]: r for r in map(json.loads, rf.read_text().splitlines())}
    cell = defaultdict(list)  # (arm, question, dim) -> [0/1 per seed]
    for iid, k in key.items():
        arm = k["run"].rstrip("0123456789")
        for dim, good in GOOD.items():
            cell[(arm, k["question_id"], dim)].append(float(rat[iid][dim] == good))
    qs = sorted({q for _, q, _ in cell})
    rng = np.random.default_rng(0)
    for dim in GOOD:
        a = {arm: np.array([np.mean(cell[(arm, q, dim)]) for q in qs]) for arm in ("sqqwen", "sqnemo")}
        diff = a["sqnemo"] - a["sqqwen"]
        boot = [diff[rng.integers(0, len(qs), len(qs))].mean() for _ in range(10000)]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        unclear = sum(1 for r in rat.values() if r[dim] == "unclear")
        print(f"{dim:15s} qwen {a['sqqwen'].mean():.3f} nemo {a['sqnemo'].mean():.3f} nemo-qwen {diff.mean():+.3f} CI[{lo:+.3f},{hi:+.3f}] unclear={unclear} q={len(qs)}")


if __name__ == "__main__":
    main()
