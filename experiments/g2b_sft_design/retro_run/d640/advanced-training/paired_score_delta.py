#!/usr/bin/env python3
"""Compare retained like-for-like D640 score directories; CPU, no model load."""
import argparse
import json
from pathlib import Path

from audit_kd_ce import bootstrap, read_arm, require_paired

PANELS = (("panel391", 391), ("heldout200", 200))


def compare(candidate_root, reference_root):
    result = {
        "scope": "one checkpoint pair; item resampling, not seed confidence",
        "sign": "candidate minus reference; positive is worse",
        "bootstrap": {"reps": 2000, "seed": 0, "confidence": .95},
        "panels": {},
    }
    for panel, expected in PANELS:
        a, a_summary, a_sources = read_arm(candidate_root, panel, score_subdir="")
        b, b_summary, b_sources = read_arm(reference_root, panel, score_subdir="")
        require_paired(a, b, panel)
        if len(a) != expected:
            raise ValueError(f"{panel}: expected {expected} rows")
        nll = [r["own"]["ans_nats"] / r["own"]["n"]
               - b[k]["own"]["ans_nats"] / b[k]["own"]["n"] for k, r in a.items()]
        eos = [r["own"]["eos_nats"] - b[k]["own"]["eos_nats"] for k, r in a.items()]
        result["panels"][panel] = {
            "items": expected,
            "answer_nats_per_token_delta": bootstrap(nll),
            "reference_eos_nats_delta": bootstrap(eos),
            "candidate": {"checkpoint": a_summary["ckpt"], "files": a_sources},
            "reference": {"checkpoint": b_summary["ckpt"], "files": b_sources},
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate_root", type=Path)
    parser.add_argument("reference_root", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.candidate_root, args.reference_root), indent=2, sort_keys=True))
