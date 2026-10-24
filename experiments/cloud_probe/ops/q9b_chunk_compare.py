#!/usr/bin/env python3
"""R3 acceptance (ledger 95366060): compare a pod chunk with the WRX chunk of the same id. Admit iff top-1 identical on >= 99.9 %
of rows AND median |delta conditional top-32 mass| <= 1e-3 AND q99 <= 1e-2. Usage: q9b_chunk_compare.py A.npz B.npz"""
import sys
import numpy as np

def compare(a_path, b_path):
    a, b = np.load(a_path), np.load(b_path)
    for k in ("micro", "b", "s", "logit_row"):
        if a[k].shape != b[k].shape or not np.array_equal(a[k], b[k]):
            return {"ok": False, "reason": f"row keys differ at {k}"}
    top1 = float((a["ids"][:, 0] == b["ids"][:, 0]).mean())
    d = np.abs(a["vals"].astype(np.float64).sum(1) - b["vals"].astype(np.float64).sum(1))
    res = {"rows": int(d.size), "top1_identical": top1, "median_dmass": float(np.median(d)), "q99_dmass": float(np.quantile(d, 0.99)),
           "max_dmass": float(d.max())}
    res["ok"] = top1 >= 0.999 and res["median_dmass"] <= 1e-3 and res["q99_dmass"] <= 1e-2
    return res

if __name__ == "__main__":
    r = compare(sys.argv[1], sys.argv[2])
    print(r)
    sys.exit(0 if r["ok"] else 1)
