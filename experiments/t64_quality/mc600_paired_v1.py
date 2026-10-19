#!/usr/bin/env python3
"""Paired MC600 comparison of two factual_likelihood_v1 runs (same items).

Reads two factual_likelihood_v1.items.json files and reports, per format (chat/plain)
and score (norm/sum), the accuracy difference B - A, a 95% paired bootstrap CI over
items, and the discordant counts.
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


def correct(item: dict, score: str) -> int:
    v = item[score]
    return int(max(range(len(v)), key=v.__getitem__) == item["ans"])


def compare(a: list, b: list, score: str, reps: int, seed: int) -> dict:
    ia, ib = {x["id"]: x for x in a}, {x["id"]: x for x in b}
    if set(ia) != set(ib):
        raise ValueError("item sets differ")
    ids = sorted(ia)
    d = [correct(ib[i], score) - correct(ia[i], score) for i in ids]
    rng = random.Random(seed)
    boot = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(reps))
    return {"n": len(d), "acc_a": sum(correct(ia[i], score) for i in ids) / len(d),
            "acc_b": sum(correct(ib[i], score) for i in ids) / len(d),
            "diff": sum(d) / len(d), "ci95": [boot[int(0.025 * reps)], boot[int(0.975 * reps) - 1]],
            "b_only": d.count(1), "a_only": d.count(-1)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("a", type=Path, help="baseline items.json")
    ap.add_argument("b", type=Path, help="candidate items.json")
    ap.add_argument("--reps", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    a, b = json.loads(args.a.read_text()), json.loads(args.b.read_text())
    out = {fmt: {s: compare(a[fmt], b[fmt], s, args.reps, args.seed) for s in ("norm", "sum")}
           for fmt in ("chat", "plain") if fmt in a and fmt in b}
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
