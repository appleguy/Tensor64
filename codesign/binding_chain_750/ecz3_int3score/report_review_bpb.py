#!/usr/bin/env python3
"""Compute the exact review_pack heldout200/fixed95 BPB pairs and gate."""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from experiments.g2b_sft_design.retro_run.review.review_pack import nll_table


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--int4-score", type=Path, required=True)
    parser.add_argument("--clipped-score", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=HERE / "work" / "scores" / "bpb-comparison.json")
    args = parser.parse_args()

    try:
        base = nll_table(args.int4_score)
        clipped = nll_table(args.clipped_score)
        rows = {}
        for name, expected_items in (("heldout200", 200), ("fixed95", 95)):
            base_bpb = float(base[name]["bpb"]["mean"])
            clipped_bpb = float(clipped[name]["bpb"]["mean"])
            if base[name]["items"] != expected_items or clipped[name]["items"] != expected_items:
                raise ValueError(f"{name}: expected {expected_items} paired items")
            if not math.isfinite(base_bpb) or not math.isfinite(clipped_bpb) or base_bpb <= 0:
                raise ValueError(f"{name}: invalid bits/byte result")
            rows[name] = {
                "items": expected_items,
                "int4_bits_per_byte": base_bpb,
                "int3_clipped_bits_per_byte": clipped_bpb,
                "relative_change_percent": (clipped_bpb / base_bpb - 1.0) * 100.0,
            }
        report = {
            "score": rows,
            "heldout200_within_1_percent": rows["heldout200"]["relative_change_percent"] <= 1.0,
            "decision": "adopt" if rows["heldout200"]["relative_change_percent"] <= 1.0 else "do_not_adopt",
        }
        output = args.out.resolve()
        try:
            output.relative_to(ROOT)
        except ValueError as exc:
            raise ValueError(f"report output must remain inside worktree {ROOT}") from exc
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(report, sort_keys=True))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        print(f"report_review_bpb: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
