#!/usr/bin/env python3
"""Recover/verify complete fixed95 rows after the human-readable formatter failed."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path


def read(path):
    return [json.loads(line) for line in path.read_bytes().splitlines() if line.strip()]


def verify(out, gate, fixed):
    g, f = read(gate), read(fixed)
    gids = {r["id"] for r in g}
    expected = [(r["id"], r["question"], r["neutral_reference"], r["answer_cap_tokens"]) for r in g]
    expected += [(r["id"], r["question"], r["answer"], 64) for r in f if r["id"] not in gids]
    rows = read(out / "answers.jsonl")
    if (len(expected) != 95 or len({r[0] for r in expected}) != 95
            or [(r["id"], r["question"], r["reference"], r["cap"]) for r in rows] != expected):
        raise ValueError("fixed95 IDs, prompts, references or caps disagree")
    for row in rows:
        if (type(row["n_tokens"]) is not int or not 0 < row["n_tokens"] <= row["cap"]
                or row["stop"] not in {"eos", "eot", "cap"} or not isinstance(row["answer"], str)):
            raise ValueError(f"invalid generated row {row['id']}")
    counts = Counter(r["stop"] for r in rows)
    summary = json.loads((out / "summary.json").read_bytes())
    if (summary["items"], summary["eos"], summary["cap"]) != (95, counts["eos"], counts["cap"]):
        raise ValueError("saved generation summary disagrees with rows")
    return rows, {k: counts[k] for k in ("eos", "eot", "cap")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("out", "gate", "fixed"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--write-readable", action="store_true")
    args = parser.parse_args()
    rows, counts = verify(args.out, args.gate, args.fixed)
    rendered = [f"# Fixed95 generated answers\n\nStop labels: {counts}\n"]
    for r in rows:
        rendered.append(
            f"\n## {r['id']} [{r['stop']}, {r['n_tokens']} tok]\n"
            f"Q: {r['question']}\nRef: {r['reference']}\nA: {r['answer']}\n")
    readable = args.out / "ANSWERS_READABLE.md"
    expected = "".join(rendered).encode("utf-8")
    if args.write_readable:
        with readable.open("xb") as file:
            file.write(expected)
    if readable.read_bytes() != expected:
        raise ValueError("readable artifact disagrees with saved generation")
    paths = [args.out / name for name in ("answers.jsonl", "summary.json", "ANSWERS_READABLE.md")]
    paths += [args.gate, args.fixed]
    print(json.dumps({"scope": "completed saved generation; no correctness or parity claim",
                      "items": len(rows), "stop_counts": counts,
                      "files": {str(p): sha256(p.read_bytes()).hexdigest() for p in paths}},
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
