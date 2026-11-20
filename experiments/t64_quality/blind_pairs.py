#!/usr/bin/env python3
"""Blind side-by-side sheets from two sample_checkpoint_panel.py JSONLs, and scoring of the ratings.

The question for every pair is the owner's definition (2026-11-19): "Which one is plausible, clear text that stays
on topic?"  Answers: A, B or = (tie).

build:  blind_pairs.py build ARM1=PANEL1.jsonl ARM2=PANEL2.jsonl --out DIR [--seed N]
        writes DIR/sheet.md (for the rater: prompt + texts A and B, no arm names) and DIR/key.json (which arm is
        A per item; keep it away from the rater), plus DIR/ratings.txt to fill in: one line per item, "<id> A|B|=".
score:  blind_pairs.py score DIR [--candidate NAME] [--require-complete]
        prints wins per arm, ties, and exact sign p-values (two-sided; optional one-sided candidate superiority),
        overall and per kind.
"""
import argparse
import json
import random
import secrets
from math import comb
from pathlib import Path


def load(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    keyed = {(r["kind"], r["prompt"]): r for r in rows}
    if not rows or len(keyed) != len(rows):
        raise ValueError(f"empty or duplicated panel keys: {path}")
    return keyed


def build(a):
    (n1, p1), (n2, p2) = (x.split("=", 1) for x in a.arms)
    d1, d2 = load(p1), load(p2)
    if d1.keys() != d2.keys():
        raise ValueError("blind arms must have exactly the same prompt keys")
    keys = list(d1)
    seed = a.seed if a.seed is not None else secrets.randbits(32)
    rng = random.Random(seed)
    order = keys[:]
    rng.shuffle(order)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if any((out / name).exists() for name in ("sheet.md", "key.json")):
        raise FileExistsError("refusing to overwrite a frozen blind sheet/key")
    key, lines = {"arms": {n1: p1, n2: p2}, "seed": seed, "items": {}}, []
    lines.append("# Blind pairs\n\nFor each item: which text is plausible, clear and on topic? Write A, B or = "
                 "in ratings.txt.\n")
    for i, k in enumerate(order, 1):
        first = rng.random() < 0.5
        a_arm, b_arm = (n1, n2) if first else (n2, n1)
        da, db = (d1, d2) if first else (d2, d1)
        iid = f"{i:02d}"
        key["items"][iid] = {"kind": k[0], "prompt": k[1], "A": a_arm, "B": b_arm}
        a_meta = f"{da[k].get('new_tokens', '?')} tokens, {da[k].get('stop', '?')}"
        b_meta = f"{db[k].get('new_tokens', '?')} tokens, {db[k].get('stop', '?')}"
        lines.append(f"## {iid} ({k[0]})\n\n**Prompt:** {k[1]}\n\n**A ({a_meta}):** {da[k]['text'].strip()}\n\n"
                     f"**B ({b_meta}):** {db[k]['text'].strip()}\n")
    (out / "sheet.md").write_text("\n".join(lines))
    (out / "key.json").write_text(json.dumps(key, indent=1))
    rt = out / "ratings.txt"
    if not rt.exists():
        rt.write_text("".join(f"{iid} \n" for iid in key["items"]))
    print(f"{len(order)} items -> {out}/sheet.md (key.json kept separate)")


def sign_p(w, l):
    n = w + l
    if n == 0:
        return 1.0
    k = min(w, l)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def sign_p_superior(w, l):
    """Exact one-sided sign test, conditioned on non-tied judgments."""
    n = w + l
    return sum(comb(n, i) for i in range(w, n + 1)) / 2 ** n if n else 1.0


def score(a):
    out = Path(a.dir)
    key = json.loads((out / "key.json").read_text())
    arms = list(key["arms"])
    if a.candidate and a.candidate not in arms:
        raise ValueError("--candidate must be an arm name in key.json")
    tally = {}
    rated = set()
    for line in (out / "ratings.txt").read_text().splitlines():
        parts = line.split()
        if len(parts) != 2:
            if a.require_complete and line.strip():
                raise ValueError(f"malformed rating line: {line!r}")
            continue
        iid, v = parts
        if iid not in key["items"] or iid in rated or v not in ("A", "B", "="):
            raise ValueError(f"unknown/duplicate/invalid rating: {line!r}")
        rated.add(iid)
        it = key["items"][iid]
        for group in ("all", it["kind"]):
            t = tally.setdefault(group, {arms[0]: 0, arms[1]: 0, "tie": 0})
            if v == "=":
                t["tie"] += 1
            elif v in ("A", "B"):
                t[it[v]] += 1
    if a.require_complete and rated != set(key["items"]):
        raise ValueError(f"incomplete ratings: {len(rated)}/{len(key['items'])}")
    for g, t in tally.items():
        result = {"group": g, **t, "sign_p_two_sided": round(sign_p(t[arms[0]], t[arms[1]]), 6)}
        if a.candidate:
            other = next(arm for arm in arms if arm != a.candidate)
            result["preregistered_candidate"] = a.candidate
            result["sign_p_one_sided_candidate_better"] = round(sign_p_superior(t[a.candidate], t[other]), 6)
        print(json.dumps(result))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("arms", nargs=2)
    b.add_argument("--out", required=True)
    b.add_argument("--seed", type=int)
    s = sub.add_parser("score")
    s.add_argument("dir")
    s.add_argument("--candidate", help="preregistered candidate arm for a one-sided superiority test")
    s.add_argument("--require-complete", action="store_true", help="reject omitted ratings")
    a = ap.parse_args()
    build(a) if a.cmd == "build" else score(a)


if __name__ == "__main__":
    main()
