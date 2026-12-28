"""Check the first sentence of saved T1 replies using the frozen Broad64 report.

Pipe the 1024, 2048, 4096 JSON from broad64_review.py into --blind, then
repeat with --round PREFIX after independent grading. This is a display
diagnostic. Never reinterpret a cut as an EOS or subtract generated positions.
"""
import argparse
import json
from pathlib import Path
import re
import sys

from broad64_review import (PANEL, REVIEWERS, RUBRICS, alternatives, apply_round,
                            report, sheet, verify_sheet)


STEPS = tuple(f"t1-layer-compass-{n}" for n in (1024, 2048, 4096))
OPENING = "saved-opening"
BOUNDARY = re.compile(r"""[.!?]+["'’”)\]}]*(?=\s|$)""")


def opening(text):
    """Mechanical cut, including closing quotes or brackets. Keep fragments intact."""
    end = BOUNDARY.search(text)
    return text[:end.end()] if end else text


def prepare(panel):
    rows = panel["requests"]
    if (panel["panel"] != PANEL or panel["rubrics"] != RUBRICS or panel["context"] != 128
            or len(rows) != 64 or tuple(panel["models"]) != STEPS):
        raise ValueError("Expected the three frozen Broad64 T1 checkpoints in order")
    decisions = {who: {} for who in REVIEWERS}
    for model in panel["models"].values():
        cases = model["cases"]
        if cases.keys() != rows.keys():
            raise ValueError("Incomplete primary")
        for key, case in cases.items():
            sig = (key, case["reason"] == "cap", case["text"])
            for who in REVIEWERS:
                value = case["grades"][who]
                if decisions[who].setdefault(sig, value) != value:
                    raise ValueError("Conflicting frozen grades for " + key)
    original = panel["models"][STEPS[-1]]["cases"]
    shortened = {k: dict(item, text=opening(item["text"])) for k, item in original.items()}
    return rows, {STEPS[-1]: original, OPENING: shortened}, decisions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--blind", action="store_true")
    action.add_argument("--round", type=Path, help="Stem for the reviewed TSV and grade files")
    args = parser.parse_args()
    rows, arms, decisions = prepare(json.load(sys.stdin))
    if args.blind:
        print(sheet(rows, alternatives(rows, arms, decisions["data"])), end="")
        return
    verify_sheet(rows, arms, decisions["data"], Path(f"{args.round}.tsv").read_bytes())
    for who in REVIEWERS:
        grades = json.loads(Path(f"{args.round}-{who}.json").read_text())
        apply_round(rows, arms, decisions[who], grades)
    result = report(rows, arms, decisions, STEPS[-1])
    result["diagnostic"] = dict(pattern=BOUNDARY.pattern, source=STEPS[-1],
                                changed=[k for k in rows
                                         if arms[STEPS[-1]][k]["text"] != arms[OPENING][k]["text"]],
                                charges_and_caps="original")
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
