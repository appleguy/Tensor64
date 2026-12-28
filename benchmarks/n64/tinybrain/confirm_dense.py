"""Compare a new dense chat score with the archived affine 128-turn confirmation."""

import argparse
from collections import Counter
import json
from pathlib import Path

from visitor_review import dense
from weight_affine_review import collect, emit_blind, panel, review_set
from weight_review import final, labels, paired_pvalue


def join(directory, dense_rows):
    rows, questions, known = collect(directory)
    previous = json.loads((directory / "grades.json").read_bytes())
    archived = labels(review_set(rows, known), previous)
    archived.update(known)
    source, _ = panel(directory.parent, "confirm")
    prompts = {k: questions[k][0] for k in source}
    chat = dense(dense_rows, prompts)
    if len(chat) != 128 or chat.keys() != source.keys():
        raise ValueError("Expected all original prompts")
    result = {}
    for k, r in source.items():
        a = rows[k]["arms"]["affine"]
        affine = dict(a, prompt=len(r["prompt"]), generated=len(a["ids"]))
        result[k] = dict(arms={"v8": affine, "dense": chat[k]})
        for reply in result[k]["arms"].values():
            n = reply["prompt"] + reply["generated"]
            if n > 128 or (not reply["stop"] and n != 128):
                raise ValueError("Turn does not use the matched total budget")
    return result, questions, archived


def compare(rows, decisions, reference="v8", candidate="dense"):
    stats, correct = {}, {}
    for model in (reference, candidate):
        metrics = Counter()
        correct[model] = good = set()
        for k, r in rows.items():
            a = r["arms"][model]
            metrics["prompt"] += a["prompt"]
            metrics["generated"] += a["generated"]
            metrics["stops"] += int(a["stop"])
            group = k[0] + k[-1]
            metrics[group + "_prompt"] += a["prompt"]
            metrics[group + "_generated"] += a["generated"]
            metrics[group + "_caps"] += int(not a["stop"])
            if a["stop"] and final(a) and decisions[k, True, final(a)]:
                good.add(k)
        metrics["useful"] = len(good)
        metrics["positions"] = metrics["prompt"] + metrics["generated"]
        s = dict(metrics, positions_per_useful=metrics["positions"]/len(good) if good else None)
        for prefix in ("E", "F"):
            items = {k[:-1] for k in rows if k.startswith(prefix)}
            for suffix in ("a", "b"):
                group = prefix + suffix
                hits = sum(k + suffix in good for k in items)
                s[group] = hits
                cost = metrics[group + "_prompt"] + metrics[group + "_generated"]
                s[group + "_positions_per_useful"] = cost / hits if hits else None
            s[prefix + "_both"] = sum({k + "a", k + "b"} <= good for k in items)
        stats[model] = s
    gains, losses = correct[candidate] - correct[reference], correct[reference] - correct[candidate]
    deltas = Counter(k[:-1] for k in gains)
    deltas.subtract(k[:-1] for k in losses)
    stats.update(gains=sorted(gains), losses=sorted(losses), paired_p=paired_pvalue(deltas.values()))
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("affine", type=Path)
    parser.add_argument("dense", type=Path)
    parser.add_argument("--grades", type=Path)
    args = parser.parse_args()
    rows, questions, known = join(args.affine, json.loads(args.dense.read_bytes()))
    subset = review_set(rows, known)
    if not args.grades:
        return emit_blind(subset, questions)
    extra = labels(subset, json.loads(args.grades.read_bytes()))
    repeat = {k for k in extra if k in known}
    result = compare(rows, {**extra, **known})
    result.update(blind_repeats=len(repeat), disagreement_ids=sorted(
        k[0] for k in repeat if extra[k] != known[k]))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

# tensor64-training-lead · Codex GPT-6 · 01a2ac1e-73f2-7923-acfc-75a2f169345a · trial-dlq.12.53.1
