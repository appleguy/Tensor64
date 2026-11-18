"""Read-only join of saved D640 fixed95 outputs to the disjoint EOS panel."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

GATE = "3851eb81335519921b70c281eb11b2a99d737e6a08119526e4039e704fcaaa53"
EOS = "bb562527db7d595d18399a96178a7e5f73a25aaa3fb27575c093109dd6b103e5"
ARMS = {
    "base": "7da0b4667e9092aaaa06ead62eb0d31849307f0480e4db4e2da57f7870757299",
    "recipe_a_s1996": "371ec877481c540290f58288a6b5ae076c8835f3ffd0d055d900dee5a65094a2",
    "extra_epoch_23b": "e46373ff2aa7665c2cb22a086fabcaba9a37127f4e9b40c72aaf36a2bfc3a02b",
    "ce_s1997_lr1e4": "ade5d3d5518c00aebac891559ae5361b7dac99626294c6277f74b38c6d32471f",
    "ce_s1997_lr3e5": "96be38252e78a9c6203f5efbd7f41c070c0789c59f7e2c88e97c2f53990f32c4",
}


def read(path, digest, size):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"wrong pinned SHA: {path}")
    rows = [json.loads(line) for line in raw.splitlines()]
    indexed = {r["id"]: r for r in rows}
    if len(rows) != size or len(indexed) != size:
        raise ValueError(f"wrong row count or duplicate IDs: {path}")
    return indexed


def classify(gate, eos, rows):
    if gate.keys() & eos.keys() or ({r["question"] for r in gate.values()} &
                                    {r["question"] for r in eos.values()}):
        raise ValueError("coherence and EOS panels must be disjoint")
    if {i for i, r in rows.items() if r["set"] == "gate"} != gate.keys():
        raise ValueError("gate membership disagreement")
    for panel, label in ((gate, "gate"), (eos, "fixed95")):
        for i, p in panel.items():
            r = rows.get(i)
            if label == "fixed95" and (p["should_terminate"] is not True or p["expected_eos"] is not True):
                raise ValueError(f"not a should-terminate item: {i}")
            cap = p["answer_cap_tokens"] if label == "gate" else 64
            expected = (label, p["question"], p["neutral_reference"], cap)
            if r is None or tuple(r[k] for k in ("set", "question", "reference", "cap")) != expected:
                raise ValueError(f"saved panel inputs disagree: {i}")
            n, stop = r["n_tokens"], r["stop"]
            if (type(n) is not int or not 0 <= n <= cap or stop not in ("eos", "eot", "cap")
                    or (stop == "cap" and n != cap)):
                raise ValueError(f"invalid saved stop row: {i}")
    return {
        "gate_labelled_eos": sum(rows[i]["stop"] == "eos" for i in gate),
        "dedicated_eos_n": len(eos),
        "dedicated_eos_stops": dict(Counter(rows[i]["stop"] for i in eos)),
        "dedicated_eos_label_at_cap": sum(rows[i]["stop"] == "eos" and rows[i]["n_tokens"] == 64 for i in eos),
        "dedicated_non_eos_ids": [i for i in eos if rows[i]["stop"] != "eos"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("gate", "eos_panel", *ARMS):
        parser.add_argument(f"--{name.replace('_', '-')}", required=True, type=Path)
    p = vars(parser.parse_args())
    gate, eos = read(p["gate"], GATE, 20), read(p["eos_panel"], EOS, 15)
    arms = {name: read(p[name], digest, 95) for name, digest in ARMS.items()}
    results = {name: classify(gate, eos, rows) for name, rows in arms.items()}
    hi, lo = arms["ce_s1997_lr1e4"], arms["ce_s1997_lr3e5"]
    pairs = Counter(f"{hi[i]['stop']}->{lo[i]['stop']}" for i in eos)
    print(json.dumps({"evidence": "SAVED_LABELS_ON_EXACT_CANDIDATE_ITEMS_NOT_FORMAL_GATE",
                      "inputs_sha256": {"gate": GATE, "eos_panel": EOS, **ARMS},
                      "arms": results, "paired_dedicated_stop_lr1e4_to_lr3e5": dict(pairs)},
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
