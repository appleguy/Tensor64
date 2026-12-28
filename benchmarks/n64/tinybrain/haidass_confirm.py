"""Blind matched W4 scores on disjoint evidence and unscripted requests.

Use GDVE labels in displayed order, as in haidass_support_review. For the
32 ordinary items, assess the rubric instead of checking an extractive key.
"""

import argparse
import json
from pathlib import Path

from haidass_support_review import add_runs, blind, known, measure, read_panels
from visitor_review import summarize


def load(panels, questions):
    rows = read_panels(panels, confirm=True)
    rubrics = {}
    for line in questions:
        k, text, rubric = line.split("\t")
        pair = k[:-2]
        if (not k.startswith("v32-") or k in rows or not text or not rubric
                or rubrics.setdefault(pair, rubric) != rubric):
            raise ValueError("Invalid paired ordinary request")
        rows[k] = dict(family="ordinary", prompt=text, answer=rubric, arms={})
    if (len(rows) != 160 or len(rubrics) != 16
            or any(k + suffix not in rows for k in rubrics for suffix in ("-a", "-b"))):
        raise ValueError("Missing wording")
    return rows


def combined(rows, decisions):
    scored = measure(rows, decisions)
    ordinary = {k[4:]: r for k, r in rows.items() if r["family"] == "ordinary"}
    lookup = {(k[4:], stop, text): value == "G" for (k, stop, text), value in decisions.items()
              if k.startswith("v32-")}
    scored["ordinary"] = summarize(ordinary, lookup)
    return scored


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("evidence", "ordinary", "base", "calibrated"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--grades", type=Path)
    parser.add_argument("--history", type=Path, help="Replace calibrated arm with the Canon history trial")
    parser.add_argument("--history-grades", type=Path)
    parser.add_argument("--without-ngram", type=Path, help="Compare removal against the history trial")
    parser.add_argument("--without-ngram-grades", type=Path)
    args = parser.parse_args()
    if (args.history and not args.grades) or (args.history_grades and not args.history):
        parser.error("--history requires --grades and --history-grades requires --history")
    if (args.without_ngram and not args.history_grades) or (args.without_ngram_grades and not args.without_ngram):
        parser.error("The lexical bypass requires a graded history control")
    rows = load([json.loads(line) for line in args.evidence.read_text().splitlines()],
                args.ordinary.read_text().splitlines())
    base = json.loads(args.base.read_bytes())
    calibrated = json.loads(args.calibrated.read_bytes())
    add_runs(rows, base, dict(base=base, calibrated=calibrated))
    grades = json.loads(args.grades.read_bytes()) if args.grades else None
    decisions = blind(rows, known(rows, {}), grades)
    if args.history:
        for row in rows.values():
            del row["arms"]["calibrated"]
        add_runs(rows, base, dict(history=json.loads(args.history.read_bytes())))
        grades = json.loads(args.history_grades.read_bytes()) if args.history_grades else None
        decisions.update(blind(rows, known(rows, decisions), grades))
    if args.without_ngram:
        for row in rows.values():
            row["arms"] = dict(base=row["arms"]["history"])
        add_runs(rows, base, dict(without_ngram=json.loads(args.without_ngram.read_bytes())))
        grades = json.loads(args.without_ngram_grades.read_bytes()) if args.without_ngram_grades else None
        decisions = blind(rows, known(rows, decisions), grades)
    if grades is not None:
        print(json.dumps(combined(rows, decisions), indent=2))


if __name__ == "__main__":
    main()

# tensor64-training-lead · Codex GPT-6 · 01a2ac1e-73f2-7923-acfc-75a2f169345a · trial-dlq.12.53.1
