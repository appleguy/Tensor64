#!/usr/bin/env python3
"""b-913l.1: scorecard rows with bootstrap CIs and per-dimension judge kappa.
  aggregate.py --gen G --judge sabi=J1.jsonl [--judge deepseek=J2.jsonl] [--out OUT.json]
Mechanical dims from the generation file: stops (stop in eos/eot), loops (repeated 4-gram >=3x), length/format (stopped, complete
sentence). Judge dims binarised: coherent 1, correct >=2 (and >=1 as partial), relevant 1, persona 1.
Resample unit = item (conversation or single prompt), 10,000 draws, seed 913.
"""
import argparse, json, random, re
from collections import Counter
from pathlib import Path

DIMS = {"coherent": lambda r: r["coherent"], "correct": lambda r: int(r["correct"] == 2), "relevant": lambda r: r["relevant"], "persona": lambda r: r["persona"]}


def loops(text, n=4, k=3):
    w = text.split()
    c = Counter(tuple(w[i:i + n]) for i in range(len(w) - n + 1))
    return bool(c) and max(c.values()) >= k


def ci(per_item, draws=10000, seed=913):
    rng = random.Random(seed)
    k = len(per_item)
    vals = sorted(sum(per_item[rng.randrange(k)] for _ in range(k)) / k for _ in range(draws))
    return [round(vals[int(.025 * draws)], 3), round(vals[int(.975 * draws) - 1], 3)]


def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(v) / n) * (b.count(v) / n) for v in set(a) | set(b))
    return None if pe == 1 else round((po - pe) / (1 - pe), 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", type=Path, required=True)
    ap.add_argument("--judge", action="append", default=[])
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    gen = [json.loads(l) for l in a.gen.read_text().splitlines() if l.strip()]
    rep = {"items": len(gen), "turns": sum(len(g["turns"]) for g in gen), "mechanical": {}, "judges": {}, "kappa": {}}
    mech = {"stop_rate": lambda t: t["stop"] in ("eos", "eot"), "loop_rate": lambda t: loops(t["answer"]),
            "format_ok": lambda t: t["stop"] in ("eos", "eot") and bool(re.search(r"[.!?]$", t["answer"].strip()))}
    for name, f in mech.items():
        per = [sum(f(t) for t in g["turns"]) / len(g["turns"]) for g in gen]
        rep["mechanical"][name] = {"mean": round(sum(per) / len(per), 3), "ci95": ci(per)}
    ratings = {}
    for spec in a.judge:
        jn, path = spec.split("=", 1)
        rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
        ratings[jn] = {(r["id"], r["turn"]): r["rating"] for r in rows if r.get("rating")}
        rep["judges"][jn] = {"rated": len(ratings[jn]), "unparsed": sum(1 for r in rows if not r.get("rating"))}
        for d, f in DIMS.items():
            per = []
            for g in gen:
                v = [f(ratings[jn][(g["id"], i)]) for i in range(len(g["turns"])) if (g["id"], i) in ratings[jn]]
                if v:
                    per.append(sum(v) / len(v))
            if per:
                rep["judges"][jn][d] = {"mean": round(sum(per) / len(per), 3), "ci95": ci(per), "items": len(per)}
    names = list(ratings)
    if len(names) == 2:
        common = sorted(set(ratings[names[0]]) & set(ratings[names[1]]))
        for d, f in DIMS.items():
            rep["kappa"][d] = {"n": len(common), "kappa": kappa([f(ratings[names[0]][k]) for k in common], [f(ratings[names[1]][k]) for k in common])}
    out = json.dumps(rep, indent=1)
    if a.out:
        a.out.write_text(out)
    print(out)


if __name__ == "__main__":
    main()
