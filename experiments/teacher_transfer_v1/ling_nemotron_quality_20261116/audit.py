"""Audit the retained Ling/Nemotron generation pair; exports no prompt/answer text."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
from statistics import median

NAMES = ("nemotron", "ling")
FILES = ("nemotron_C_p24_items.jsonl", "ling_L_p16_items.jsonl", "pairs.jsonl", "key.jsonl")


def read_rows(path):
    raw = path.read_bytes()
    rows = {}
    for line in raw.splitlines():
        row = json.loads(line)
        rid = row["id"]
        if type(rid) is not str or not rid or rid in rows:
            raise ValueError(f"{path.name}: invalid or duplicate id")
        rows[rid] = row
    if not rows:
        raise ValueError(f"{path.name}: empty input")
    return rows, hashlib.sha256(raw).hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def summarize(ids, data):
    selected = [[data[name][i] for i in ids] for name in NAMES]
    counts = Counter((n["finish"], l["finish"]) for n, l in zip(*selected))
    paired = [int(l["finish"] == "eos") - int(n["finish"] == "eos") for n, l in zip(*selected)]
    rng = random.Random(1996)
    reps = 4000
    draws = sorted(sum(rng.choices(paired, k=len(ids))) / len(ids) for _ in range(reps))
    return {
        "items": len(ids),
        "finish_pairs_nemotron_then_ling": {"/".join(k): v for k, v in sorted(counts.items())},
        "ling_minus_nemotron_eos_rate": sum(paired) / len(ids),
        "paired_item_bootstrap_percentile_95": [draws[int(.025*reps)], draws[int(.975*reps)-1]],
        "arms": {
            name: {
                "reported_eos": sum(r["finish"] == "eos" for r in rows),
                "reported_limit": sum(r["finish"] == "limit" for r in rows),
                "median_answer_utf8_bytes_stripped": median(len(r["answer"].strip().encode()) for r in rows),
                "median_logged_answer_token_count": median(r["n"] for r in rows),
                "median_logged_think_token_count": median(len(r["think"]["ids"]) for r in rows),
                "rows_with_think_tokens": sum(bool(r["think"]["ids"]) for r in rows),
            } for name, rows in zip(NAMES, selected)
        },
    }


def audit(directory):
    inputs = [read_rows(directory / file) for file in FILES]
    (nemotron, ling, pairs, key) = (rows for rows, _ in inputs)
    shared = sorted(nemotron.keys() & ling.keys())
    require(set(shared) == pairs.keys() == key.keys(), "blind packet is not the exact intersection")
    data = dict(zip(NAMES, (nemotron, ling)))
    for rows in data.values():
        for row in rows.values():
            require(row["answer_mode"] == "direct" and row["finish"] in ("eos", "limit")
                    and type(row["n"]) is int and row["n"] == len(row["ids"]) > 0
                    and isinstance(row["think"]["ids"], list) and row["answer"].strip(),
                    "unrecognized generation schema or finish")
    for i in shared:
        require(nemotron[i]["prompt"] == ling[i]["prompt"] == pairs[i]["question"], "question mismatch")
        require({key[i]["A"], key[i]["B"]} == set(NAMES), "invalid permutation")
        for side in "AB":
            require(pairs[i]["answer_" + side] == data[key[i][side]][i]["answer"].strip(),
                    "blinded answer does not match source run")
        require(pairs[i]["reference"] is None or bool(pairs[i]["reference"].strip()),
                "empty reference present")
    with_ref = [i for i in shared if pairs[i]["reference"] is not None]
    no_ref = [i for i in shared if pairs[i]["reference"] is None]
    require(with_ref and no_ref, "missing a reference stratum")
    return {
        "evidence_class": "RETAINED_GENERATION_FINISH_LABELS_NOT_QUALITY_OR_REFERENCE_BPB",
        "sha256": dict(zip(FILES, (h for _, h in inputs))),
        "input_rows": {name: len(rows) for name, rows in data.items()},
        "unmatched_input_rows": {name: len(rows)-len(shared) for name, rows in data.items()},
        "blind_verdict_file_present": (directory / "verdicts.jsonl").is_file(),
        "all_matched": summarize(shared, data),
        "has_reference": summarize(with_ref, data),
        "no_reference": summarize(no_ref, data),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.directory), sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
