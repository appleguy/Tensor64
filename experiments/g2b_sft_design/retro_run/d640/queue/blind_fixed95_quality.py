"""Blind a matched Fixed95 A/B comparison and join frozen quality ratings."""

import argparse
from collections import Counter
from hashlib import sha256
import hmac
import json
from pathlib import Path
import secrets

from postprocess_fixed95 import read, verify

GATE_SHA = "3851eb81335519921b70c281eb11b2a99d737e6a08119526e4039e704fcaaa53"
FIXED_SHA = "1e8b5f752c862b684f54eb37da274188d140510c8f7172f2f6692bb616428a13"
CRITERIA = ("correct", "complete", "no_runaway_repetition")
STOPS = ("eos", "eot", "cap")


def blind(parent, continued, gate, secret):
    fields = ("id", "question", "reference", "cap")
    if len(parent) != len(continued):
        raise ValueError("arms differ in length")
    questions, keys = [], []
    for a, b in zip(parent, continued):
        if any(a[k] != b[k] for k in fields):
            raise ValueError("arms do not match on ID, question, reference and cap")
        rid = a["id"]
        pair = hmac.digest(secret, b"id:" + rid.encode(), "sha256").hex()[:24]
        swap = hmac.digest(secret, b"side:" + rid.encode(), "sha256")[0] & 1
        left, right = (b, a) if swap else (a, b)
        questions.append({"id": pair, "question": a["question"], "reference": a["reference"],
                          "must_include": gate.get(rid, {}).get("must_include", []),
                          "A": left["answer"], "B": right["answer"]})
        keys.append({"id": pair, "continued_side": "A" if swap else "B",
                     "cohort": "gate_labelled" if rid in gate else "other",
                     "stop_parent": a["stop"], "stop_continued": b["stop"]})
    if len({row["id"] for row in keys}) != len(keys):
        raise ValueError("duplicate items in review")
    return sorted(questions, key=lambda r: r["id"]), sorted(keys, key=lambda r: r["id"])


def score(keys, ratings):
    a, b = ({r["id"]: r for r in rows} for rows in (keys, ratings))
    if not a or len(a) != len(keys) or len(b) != len(ratings) or a.keys() != b.keys():
        raise ValueError("ratings must cover exactly the frozen pair IDs")
    outcomes = {}
    for pair in sorted(a):
        key, rating = a[pair], b[pair]
        new = key["continued_side"]
        cohort = key["cohort"]
        if new not in ("A", "B") or cohort not in ("gate_labelled", "other"):
            raise ValueError("invalid private mapping")
        old = "B" if new == "A" else "A"
        counts = outcomes.setdefault(cohort, Counter())
        counts["n"] += 1
        qual = {}
        for arm, side in (("parent", old), ("continued", new)):
            flags = rating[side]
            if set(flags) != set(CRITERIA) or any(type(v) is not bool for v in flags.values()):
                raise ValueError("each arm requires all three Boolean flags")
            stop = key["stop_" + arm]
            if stop not in STOPS:
                raise ValueError("invalid stop")
            qual[arm] = flags["correct"] and flags["complete"]
            counts[arm + "_correct_complete"] += qual[arm]
            counts[arm + "_premature_eos"] += stop == "eos" and not flags["complete"]
            counts[arm + "_runaway_repetition"] += not flags["no_runaway_repetition"]
            counts[f"{arm}_stop_{stop}"] += 1
        counts["correct_complete_improved"] += qual["continued"] and not qual["parent"]
        counts["correct_complete_regressed"] += qual["parent"] and not qual["continued"]
    return outcomes


def require_pin(path, expected):
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"{path.name} disagrees with pinned job33 SHA")


def write(path, rows):
    with path.open("x", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("blind")
    for field in ("parent", "continued", "gate", "fixed", "questions", "private_key"):
        make.add_argument(field, type=Path)
    make.add_argument("--parent-sha", required=True)
    make.add_argument("--continued-sha", required=True)
    join = commands.add_parser("score")
    for field in ("private_key", "ratings"):
        join.add_argument(field, type=Path)
    join.add_argument("--ratings-sha", required=True)
    args = parser.parse_args()
    if args.command == "score":
        require_pin(args.ratings, args.ratings_sha)
        print(json.dumps(score(read(args.private_key), read(args.ratings)), indent=2, sort_keys=True))
        return
    require_pin(args.fixed, FIXED_SHA)
    require_pin(args.gate, GATE_SHA)
    for arm in ("parent", "continued"):
        require_pin(getattr(args, arm) / "answers.jsonl", getattr(args, arm + "_sha"))
    parent, continued = (verify(directory, args.gate, args.fixed)[0]
                         for directory in (args.parent, args.continued))
    gate = {row["id"]: row for row in read(args.gate)}
    if len(gate) != 20:
        raise ValueError("expected 20 unique gate-labelled items")
    questions, keys = blind(parent, continued, gate, secrets.token_bytes(32))
    write(args.private_key, keys)
    write(args.questions, questions)


if __name__ == "__main__":
    import os
    os.umask(0o077)
    main()
