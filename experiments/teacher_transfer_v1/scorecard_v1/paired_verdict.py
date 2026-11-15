#!/usr/bin/env python3
"""b-913l.4.1: paired per-seed scorecard comparison of SFT checkpoints (cells <ARM>-s<seed>) from judge_qwen_<cell>.jsonl.
Per item score = mean over its turns; paired item-level bootstrap (10,000 resamples, seed 913), 95% CI, per seed and seed-pooled.
  paired_verdict.py DIR A B [--seeds 1996 1997 1998]   prints B-A (positive = B better) per dimension
Dims: coherent (rate), correct (rate of rating 2), relevant, persona; 'score' = mean of the four on 0-1.
"""
import argparse, json, random
from collections import defaultdict
from pathlib import Path

D = {"coherent": lambda r: r["coherent"], "correct": lambda r: r["correct"] == 2, "relevant": lambda r: r["relevant"], "persona": lambda r: r["persona"]}


def cell(dir, name):
    per = defaultdict(lambda: defaultdict(list))
    for l in (dir / f"judge_qwen_{name}.jsonl").read_text().splitlines():
        r = json.loads(l)
        if not r.get("rating"):
            continue
        for d, f in D.items():
            per[r["id"]][d].append(float(f(r["rating"])))
        per[r["id"]]["score"].append(sum(float(f(r["rating"])) for f in D.values()) / 4)
    return {i: {d: sum(v) / len(v) for d, v in x.items()} for i, x in per.items()}


def boot(diffs, draws=10000):
    rng = random.Random(913); k = len(diffs)
    v = sorted(sum(diffs[rng.randrange(k)] for _ in range(k)) / k for _ in range(draws))
    return sum(diffs) / k, v[int(.025 * draws)], v[int(.975 * draws) - 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path); ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("--seeds", nargs="*", default=["1996", "1997", "1998"])
    x = ap.parse_args()
    pooled = defaultdict(list)
    for s in x.seeds:
        A, B = cell(x.dir, f"{x.a}-s{s}"), cell(x.dir, f"{x.b}-s{s}")
        ids = sorted(set(A) & set(B))
        for d in list(D) + ["score"]:
            diffs = [B[i][d] - A[i][d] for i in ids]
            pooled[d] += diffs
            m, lo, hi = boot(diffs)
            print(f"{x.b}-{x.a} seed {s} {d:9s} n={len(ids)} A={sum(A[i][d] for i in ids)/len(ids):.3f} B={sum(B[i][d] for i in ids)/len(ids):.3f} diff={m:+.3f} CI[{lo:+.3f},{hi:+.3f}]")
    for d, v in pooled.items():
        m, lo, hi = boot(v)
        print(f"{x.b}-{x.a} POOLED {d:9s} n={len(v)} diff={m:+.3f} CI[{lo:+.3f},{hi:+.3f}]")


if __name__ == "__main__":
    main()
