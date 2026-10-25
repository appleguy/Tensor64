#!/usr/bin/env python3
"""Per-set contamination counts from two `go/contain` reports over the public item rows (`public_sets.py contain-export`).

Inputs: the report of `contain -mode exact` and the report of `contain -mode shingle -n 8` run with the same item directory.
Row ids are `<set>/<item>#stem|#gold` (the question stem, and the stem with its gold answer) or, for BLiMP,
`blimp/<phenomenon>/<n>#good|#bad`; the report's `domain` is the input file name (the set).

FLAG RULE, declared before any scan result existed (never tuned afterwards):
  an item is FLAGGED when any of
    EXACT-GOLD    the whole normalised stem+gold string occurs contiguously in the training text (exact mode, 4 words or more);
    EXACT-STEM    the whole normalised stem occurs contiguously in the training text (same conditions);
    SHINGLE-GOLD  at least 50% of the distinct 8-word windows of the stem+gold row occur in the training text.
  BLiMP pairs: the pair is FLAGGED when either sentence meets EXACT or SHINGLE (the row itself is the sentence).
  Also reported, never used to flag: items with at least one shared 8-word window, at 25% or more, and at 100%.
  Items too short to be scanned (exact: fewer than 4 words; 8-word windows: fewer than 8 words) are counted as UNSCANNED for
  that mode, not as clean. Exact matching misses re-spelled, re-OCRed or paraphrased copies, so every count is a LOWER bound.

usage: contain_items_summary_v1.py --exact exact.json --shingle sh8.json [--out summary.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict

FLAG_FRAC = 0.5
TIERS = (("any", 0.0), ("ge25", 0.25), ("ge50", 0.5), ("all", 1.0))


KINDS = ("stem", "gold", "good", "bad")
COUNT_KEYS = [f"{k}_{m}" for k in KINDS for m in ("exact", "exact_unscanned", "sh8_unscanned", *[f"sh8_{t}" for t, _ in TIERS])]


def item_key(row_id: str) -> tuple[str, str]:
    key, _, kind = row_id.rpartition("#")
    return key, kind


def summarize(exact: list[dict], shingle: list[dict]) -> dict:
    ex = {r["id"]: r for r in exact}
    sh = {r["id"]: r for r in shingle}
    sets: dict[str, dict[str, set]] = defaultdict(lambda: defaultdict(set))
    domain_of = {}
    for r in list(exact) + list(shingle):
        key, kind = item_key(r["id"])
        sets[r["domain"]]["items"].add(key)
        domain_of[key] = r["domain"]
    out = {}
    for dom, d in sorted(sets.items()):
        counts = defaultdict(int, {k: 0 for k in COUNT_KEYS})
        counts["items"] = len(d["items"])
        for key in sorted(d["items"]):
            if dom == "blimp":
                kinds = ("good", "bad")
            else:
                kinds = ("stem", "gold")
            flagged = False
            for kind in kinds:
                rid = f"{key}#{kind}"
                e, s = ex.get(rid), sh.get(rid)
                if e is not None:
                    if e["distinct_shingles"] == 0:
                        counts[f"{kind}_exact_unscanned"] += 1
                    elif e["matched"] >= 1:
                        counts[f"{kind}_exact"] += 1
                        flagged = True
                if s is not None:
                    if s["distinct_shingles"] == 0:
                        counts[f"{kind}_sh8_unscanned"] += 1
                    else:
                        for name, thr in TIERS:
                            if (s["matched"] >= 1) if name == "any" else (s["frac"] >= thr):
                                counts[f"{kind}_sh8_{name}"] += 1
                        if kind != "stem" and s["frac"] >= FLAG_FRAC:  # stem windows only count through the exact rule
                            flagged = True
            counts["flagged"] += int(flagged)
        counts["kept"] = counts["items"] - counts["flagged"]
        out[dom] = dict(counts)
    return out


def markdown(summary: dict) -> str:
    cols = ["items", "flagged", "kept", "gold_exact", "stem_exact", "gold_sh8_any", "gold_sh8_ge25", "gold_sh8_ge50", "gold_sh8_all",
            "gold_exact_unscanned", "gold_sh8_unscanned"]
    lines = ["| set | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for dom, c in summary.items():
        if dom == "blimp":
            c = {**c, "gold_exact": c.get("good_exact", 0) + c.get("bad_exact", 0), "stem_exact": 0,
                 "gold_sh8_any": c.get("good_sh8_any", 0) + c.get("bad_sh8_any", 0),
                 "gold_sh8_ge25": c.get("good_sh8_ge25", 0) + c.get("bad_sh8_ge25", 0),
                 "gold_sh8_ge50": c.get("good_sh8_ge50", 0) + c.get("bad_sh8_ge50", 0),
                 "gold_sh8_all": c.get("good_sh8_all", 0) + c.get("bad_sh8_all", 0),
                 "gold_exact_unscanned": c.get("good_exact_unscanned", 0) + c.get("bad_exact_unscanned", 0),
                 "gold_sh8_unscanned": c.get("good_sh8_unscanned", 0) + c.get("bad_sh8_unscanned", 0)}
        lines.append(f"| {dom} | " + " | ".join(str(c.get(k, 0)) for k in cols) + " |")
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--exact", required=True)
    ap.add_argument("--shingle", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    summary = summarize(json.load(open(a.exact)), json.load(open(a.shingle)))
    if a.out:
        json.dump(summary, open(a.out, "w"), indent=2, sort_keys=True)
    print(markdown(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
