#!/usr/bin/env python3
"""Summarize token diversity and repeated n-grams in saved sample JSONL."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def repeated_ngram_fraction(token_ids: list[int], size: int) -> float:
    ngrams = [tuple(token_ids[i : i + size]) for i in range(len(token_ids) - size + 1)]
    if not ngrams:
        return 0.0
    counts = Counter(ngrams)
    repeated = sum(count - 1 for count in counts.values() if count > 1)
    return repeated / len(ngrams)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    groups = defaultdict(list)
    for line_number, line in enumerate(args.samples.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        token_ids = record.get("generated_token_ids")
        if not isinstance(token_ids, list) or len(token_ids) != int(record["generated_tokens"]):
            raise ValueError(f"missing or inconsistent token IDs on line {line_number}")
        decode = record["decode"]
        key = (
            record["variant"],
            int(record["training_seed"]),
            int(record["training_tokens"]),
            float(decode["temperature"]),
            int(decode["top_k"]),
            int(decode.get("no_repeat_ngram_size", 0)),
        )
        groups[key].append(token_ids)

    if not groups:
        raise ValueError("sample file contains no records")

    summaries = []
    for key, sequences in sorted(groups.items()):
        records = []
        for token_ids in sequences:
            records.append(
                {
                    "unique_token_fraction": len(set(token_ids)) / len(token_ids),
                    "repeated_bigram_fraction": repeated_ngram_fraction(token_ids, 2),
                    "repeated_trigram_fraction": repeated_ngram_fraction(token_ids, 3),
                }
            )
        summaries.append(
            {
                "variant": key[0],
                "training_seed": key[1],
                "training_tokens": key[2],
                "temperature": key[3],
                "top_k": key[4],
                "no_repeat_ngram_size": key[5],
                "sample_count": len(records),
                "metrics_mean": {
                    name: sum(record[name] for record in records) / len(records)
                    for name in records[0]
                },
            }
        )

    result = {"sample_file": str(args.samples.resolve()), "groups": summaries}
    serialized = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        output = args.output.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(serialized, encoding="utf-8")
    print(serialized, end="")


if __name__ == "__main__":
    main()
