"""Descriptive paired saved-stop comparison; no model calls or correctness claim."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from postprocess_fixed95 import read, verify


def compare(a, b, gate):
    keys = ("id", "question", "reference", "cap")
    left = [tuple(r[k] for k in keys) for r in a]
    right = [tuple(r[k] for k in keys) for r in b]
    ids = {r[0] for r in left}
    if left != right or len(left) != 95 or len(ids) != 95 or len(gate) != 20 or not gate <= ids:
        raise ValueError("fixed95 arms do not bind the exact same items")
    result = {}
    for name, members in (("gate_labelled", gate), ("other", ids - gate)):
        pairs = Counter((p["stop"], q["stop"]) for p, q in zip(a, b) if p["id"] in members)
        result[name] = {"n": sum(pairs.values()), "reference_eos": sum(n for (s, _), n in pairs.items() if s == "eos"),
                        "candidate_eos": sum(n for (_, s), n in pairs.items() if s == "eos"),
                        "stops_reference_to_candidate": {f"{x}->{y}": n for (x, y), n in sorted(pairs.items())}}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("reference", "candidate", "gate", "fixed"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    rows = [verify(path, a.gate, a.fixed)[0] for path in (a.reference, a.candidate)]
    paths = {"reference_answers": a.reference / "answers.jsonl", "candidate_answers": a.candidate / "answers.jsonl",
             "gate": a.gate, "fixed": a.fixed}
    print(json.dumps({"scope": "paired descriptive saved stops; no formal EOS/coherence gate, inference, or causal claim",
                      "files": {k: {"path": str(v), "sha256": sha256(v.read_bytes()).hexdigest()} for k, v in paths.items()},
                      "cohorts": compare(*rows, {r["id"] for r in read(a.gate)})}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
