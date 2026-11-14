#!/usr/bin/env python3
"""t-train.18: classify each candidate eval item against every SFT training source.

For each eval item (question, plus answer when it has one) report, per training source, an exact
normalised match and the longest shared word n-gram window hit (default 8 words). Output carries
ids, counts and hashes only, never dataset text, and goes to a Tensor64-Private path.

  eval_overlap_inventory.py --train name=path ... --eval name=path:field[,field] ... --out OUT.json
Train files: JSONL with `turns` [[role,text],...]; eval files: JSONL rows with the named text fields.
"""
import argparse, hashlib, json, re, sys
from pathlib import Path

N = 8


def norm(t: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", t.lower()).split())


def grams(words, n=N):
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


def load_train(path: Path):
    """Return (set of normalised turn texts, set of word n-grams) over every turn."""
    texts, g = set(), set()
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        for _role, text in r.get("turns", []):
            n = norm(text)
            texts.add(n)
            g |= grams(n.split())
    return texts, g


def classify(item_texts, texts, g):
    exact = any(norm(t) in texts for t in item_texts)
    hit = any(grams(norm(t).split()) & g for t in item_texts)
    return exact, hit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True, help="name=path")
    ap.add_argument("--eval", nargs="+", required=True, help="name=path:field[,field]")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    train = {}
    for spec in a.train:
        name, p = spec.split("=", 1)
        train[name] = load_train(Path(p))
    report = {"ngram_words": N, "train_sha256": {}, "eval": {}}
    for spec in a.train:
        name, p = spec.split("=", 1)
        report["train_sha256"][name] = hashlib.sha256(Path(p).read_bytes()).hexdigest()
    for spec in a.eval:
        name, rest = spec.split("=", 1)
        path, fields = rest.rsplit(":", 1)
        rows = [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]
        res = {"rows": len(rows), "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(), "per_source": {}, "suspect_rows": []}
        suspect = set()
        for tname, (texts, g) in train.items():
            ne = nh = 0
            for i, r in enumerate(rows):
                ex, hit = classify([r[f] for f in fields.split(",") if r.get(f)], texts, g)
                ne += ex
                nh += hit
                if ex or hit:
                    suspect.add(i)
            res["per_source"][tname] = {"exact": ne, "ngram_hit": nh}
        res["suspect_rows"] = sorted(suspect)
        res["suspect_count"] = len(suspect)
        report["eval"][name] = res
    a.out.write_text(json.dumps(report, indent=1))
    for n, r in report["eval"].items():
        print(n, "rows", r["rows"], "suspect", r["suspect_count"], {k: (v["exact"], v["ngram_hit"]) for k, v in r["per_source"].items()})


if __name__ == "__main__":
    sys.exit(main())
