#!/usr/bin/env python3
"""Rough topic share of a token .bin (uint16, BOS-separated documents), by keyword counts on sampled documents.

Samples N random documents (seeded), decodes them, and gives each document the topic whose keyword list has the
most hits per 1,000 words, or "other" when no topic reaches MIN_HITS. A keyword heuristic, not a classifier: use it
to compare slots and corpus options, and spot-check the printed examples.

usage: topic_share.py TOKENIZER.json BIN [BIN ...] [--n 1500] [--seed 7] [--examples 2]
"""
import argparse
import json
import random
import re
from collections import Counter

import numpy as np
from tokenizers import Tokenizer

BOS = 0
MIN_HITS = 3
TOPICS = {
    "health/medical": "health disease patients patient symptoms treatment doctor medical blood cancer diabetes infection "
                      "pain therapy diet nutrition vitamin heart risk clinical hospital medication drug brain chronic "
                      "obesity immune surgery anxiety depression",
    "education/school": "students student teachers teacher school learning classroom lesson curriculum education skills "
                        "course college university grade",
    "science/nature": "species energy water cells plants animals climate earth temperature scientists research carbon "
                      "ocean soil atoms chemical physics planet solar",
    "history/politics": "war century king government history empire president political battle army emperor colonial "
                        "historical revolution ancient",
    "business/tech": "business company market customers software data technology online marketing product services "
                     "computer internet financial",
    "religion": "god church jesus bible faith christ prayer spiritual lord religious",
    "arts/culture": "music art film book novel poem artist song culture museum painting",
    "home/food/hobby": "recipe cook food kitchen garden home dog cat travel game sport team",
}
KW = {t: set(w.split()) for t, w in TOPICS.items()}


def docs_at(arr, rng, n):
    out, size = [], len(arr)
    while len(out) < n:
        p = rng.randrange(0, size - 4096)
        win = np.asarray(arr[p:p + 8192])
        b = np.flatnonzero(win == BOS)
        if len(b) < 2:
            continue
        out.append(win[b[0] + 1:b[1]].tolist())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tokenizer")
    ap.add_argument("bins", nargs="+")
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--examples", type=int, default=2)
    a = ap.parse_args()
    tok = Tokenizer.from_file(a.tokenizer)
    for path in a.bins:
        rng = random.Random(a.seed)
        arr = np.memmap(path, dtype=np.uint16, mode="r")
        counts, ex = Counter(), {}
        for ids in docs_at(arr, rng, a.n):
            text = tok.decode(ids)
            words = re.findall(r"[a-z]+", text.lower())
            if not words:
                continue
            c = Counter(words)
            hits = {t: sum(c[w] for w in kw) for t, kw in KW.items()}
            best = max(hits, key=hits.get)
            topic = best if hits[best] >= MIN_HITS else "other"
            counts[topic] += 1
            ex.setdefault(topic, [])
            if len(ex[topic]) < a.examples:
                ex[topic].append(text[:160].replace("\n", " "))
        n = sum(counts.values())
        print(json.dumps({"bin": path, "docs": n,
                          "share": {t: round(v / n, 3) for t, v in counts.most_common()}}))
        for t, v in ex.items():
            for s in v:
                print(f"  [{t}] {s}")


if __name__ == "__main__":
    main()
