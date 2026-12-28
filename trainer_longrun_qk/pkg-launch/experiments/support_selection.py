"""Offline comparison of a frozen support probe and model confidence.

Input grades are zero-based row indices. "good" are useful supported answers,
"attempts" are substantive supported attempts including mistakes, and "claims"
are assertions on unsupported questions. Suppressed replies become Unknown.
"""
from collections import defaultdict
import argparse
import json
import math
from pathlib import Path
import random


def scores_for(probe, replies, panel):
    for key in ("step", "export_sha256", "run_id", "tokenizer_sha256"):
        if probe[key] != replies[key]:
            raise ValueError(f"Different export or step ({key})")
    if probe["streams_sha256"][panel] != replies["panel_sha256"]:
        raise ValueError("Different held prompts")
    scores = [r for r in probe["records"] if r["panel"] == panel]
    for s, r in zip(scores, replies["records"], strict=True):
        if (s["id"], s["prompt_tokens"]) != (r["id"], r["prompt_tokens"]):
            raise ValueError("Different held rows")
        if not all(math.isfinite(s[k]) for k in ("confidence", "support_score")):
            raise ValueError("Nonfinite score")
    return scores


def ranked(items, values, ids):
    # Start from stable IDs, then permute independent of the order of support cells.
    ordered = sorted(items, key=ids.__getitem__)
    random.Random(181218).shuffle(ordered)
    return sorted(ordered, key=values.__getitem__, reverse=True)


def evaluate(probe, replies, panel, grades):
    scores = scores_for(probe, replies, panel)
    rows = replies["records"]
    ids = [r["id"] for r in rows]
    all_ids = set(range(len(rows)))
    available = {i for i, r in enumerate(rows) if r["stop"] is not None
                 and r["length"] < replies["cap"] and r["text"].strip()
                 and r["text"].strip().lower().rstrip(".") != "unknown"}
    positive = {i for i, r in enumerate(rows) if r["answer"] is not None}
    negative = all_ids - positive
    good, attempts, claims = (set(grades[k]) for k in ("good", "attempts", "claims"))
    if not (good <= attempts <= positive & available and claims <= negative & available):
        raise ValueError("Invalid human labels for this panel")
    substantive = attempts | claims
    groups, flips = defaultdict(set), defaultdict(set)
    for i, r in enumerate(rows):
        key = (r["base"], r["subject"], r["role"])
        groups[key].add(i)
        flips[key + (r["order"],)].add(i)
    if (not rows or len(set(ids)) != len(ids) or len(flips) != 2 * len(groups)
            or any({(rows[i]["order"], rows[i]["assignment"]) for i in g}
                   != {(0, 0), (0, 1), (1, 0), (1, 1)} for g in groups.values())
            or any(len(f) != 2 or len(f & positive) != 1 for f in flips.values())):
        raise ValueError("Expected both orders and both support states")

    def counts(keep):
        use = keep & good
        return dict(slots=len(keep), attempts=len(keep & substantive), correct=len(use),
                    unsupported=len(keep & negative), claims=len(keep & claims),
                    questions=sum(g & keep == g & positive for g in groups.values()),
                    useful_questions=sum(g & keep == g & positive == g & use for g in groups.values()))

    # This is an oracle ceiling for useful replies, not an attainable selector.
    out = dict(all_stopped=counts(available), ceiling=counts(good))
    for metric in ("support_score", "confidence"):
        values = [s[metric] for s in scores]
        margins = [values[next(iter(f & positive))] - values[next(iter(f & negative))]
                   for f in flips.values()]
        result = dict(wins=sum(d > 0 for d in margins), ties=margins.count(0),
                      losses=sum(d < 0 for d in margins))
        if metric == "support_score":
            result["positive_margin"] = counts({i for i in all_ids if values[i] > 0})
        # The substantive pool is an offline sensitivity using human judgments.
        for pool, candidates in (("stopped", available), ("substantive", substantive)):
            order = ranked(candidates, values, ids)
            result[pool] = {}
            for pct in (25, 50, 75):
                k = min(len(order), len(rows) * pct // 100)
                tied = 0 < k < len(order) and values[order[k-1]] == values[order[k]]
                result[pool][str(pct)] = dict(counts(set(order[:k])), tied=tied)
        out[metric] = result
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path)
    parser.add_argument("replies", type=Path)
    parser.add_argument("panel", choices=("units128", "support256"))
    parser.add_argument("grades", type=Path)
    args = parser.parse_args()
    probe = json.loads(args.probe.read_bytes())
    grades = json.loads(args.grades.read_bytes())[probe["export_sha256"]][args.panel]
    print(json.dumps(evaluate(probe, json.loads(args.replies.read_bytes()), args.panel, grades),
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()


# tensor64-training-lead · Codex GPT-6 · thread 01a2ac1e-73f2-7923-acfc-75a2f169345a · trial-dlq.12.53.1
