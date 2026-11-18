#!/usr/bin/env python3
"""Audit retained generated-answer rows; not a promotion scorer."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

PANELS = {"answers": 95, "answers_heldout200": 200}
ARMS = ("base", "sft")
INPUT_FIELDS = ("set", "question", "reference", "cap")


def read_panel(root, arm, panel, count):
    path = root / arm / panel / "answers.jsonl"
    raw = path.read_bytes()
    rows = {}
    for line in raw.splitlines():
        row = json.loads(line)
        ident = row["id"]
        if not isinstance(ident, str) or not ident or ident in rows:
            raise ValueError(f"{path}: invalid or duplicate ID")
        cap, size, stop = row["cap"], row["n_tokens"], row["stop"]
        if (type(cap) is not int or type(size) is not int or not 0 <= size <= cap
                or cap <= 0 or stop not in ("eos", "cap")
                or (stop == "cap" and size != cap)
                or row["set"] not in ("gate", "fixed95")):
            raise ValueError(f"{path}: invalid stop row {ident}")
        rows[ident] = row
    observed = Counter(r["stop"] for r in rows.values())
    expected = {"items": count, "eos": observed["eos"], "cap": observed["cap"]}
    summary = json.loads(path.with_name("summary.json").read_bytes())
    if len(rows) != count or any(summary.get(k) != v for k, v in expected.items()):
        raise ValueError(f"{path}: wrong row count or inconsistent summary")
    return rows, hashlib.sha256(raw).hexdigest()


def audit(root):
    data, hashes = {}, {}
    for panel, count in PANELS.items():
        base, hashes[f"base/{panel}"] = read_panel(root, "base", panel, count)
        sft, hashes[f"sft/{panel}"] = read_panel(root, "sft", panel, count)
        if base.keys() != sft.keys() or any(
            (any(base[i][k] != sft[i][k] for k in INPUT_FIELDS)
             or base[i].get("topic") != sft[i].get("topic")) for i in base
        ):
            raise ValueError(f"{panel}: mismatched paired inputs")
        data[panel] = dict(zip(ARMS, (base, sft)))
    fixed, held = (data[p] for p in PANELS)
    for arm in ARMS:
        if any(held[arm].get(i) != r for i, r in fixed[arm].items()):
            raise ValueError(f"{arm}: fixed95 not identically nested in heldout200")
    ids = fixed["base"].keys()
    gate = {i for i in ids if fixed["base"][i]["set"] == "gate"}
    extra = held["base"].keys() - ids
    if len(gate) != 20 or any(held["base"][i]["set"] == "gate" for i in extra):
        raise ValueError("unexpected gate labels")

    def counts(panel, selected):
        return {"items": len(selected), **{
            f"{arm}_eos": sum(panel[arm][i]["stop"] == "eos" for i in selected)
            for arm in ARMS
        }}

    return {
        "scope": "saved stop labels only; no promotion, correctness or on-device parity",
        "answers_sha256": hashes,
        "fixed95": counts(fixed, ids),
        "fixed95_gate_labelled": counts(fixed, gate),
        "fixed95_other": counts(fixed, ids - gate),
        "heldout200": counts(held, held["base"]),
        "heldout200_minus_fixed95": counts(held, extra),
        "identically_nested_rows_per_arm": len(ids),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(audit(parser.parse_args().root), indent=2, sort_keys=True))
