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

from experiments.g2b_sft_design.retro_run.review.review_pack import load, nll_table


def verify_pairing(base: Path, candidate: Path) -> None:
    """Reject comparisons where the same counts hide different scored items."""
    def ids(path: Path, count: int) -> set[str]:
        rows = load(path)
        values = [row["id"] for row in rows]
        if (len(values) != count or any(not isinstance(i, str) or not i for i in values)
                or len(set(values)) != count):
            raise ValueError(f"{path.name}: expected {count} unique, nonempty item IDs")
        return set(values)

    baseline_sets = base.parent / "sets"
    candidate_sets = candidate.parent / "sets"
    for name in ("fixed95.jsonl", "panel391_ids.jsonl", "heldout200_ids.jsonl"):
        if (baseline_sets / name).read_bytes() != (candidate_sets / name).read_bytes():
            raise ValueError(f"{name}: baseline and candidate review inputs differ")
    fixed = ids(baseline_sets / "fixed95.jsonl", 95)
    panel = ids(baseline_sets / "panel391_ids.jsonl", 391)
    heldout = ids(baseline_sets / "heldout200_ids.jsonl", 200)
    if not heldout <= fixed | panel or heldout & fixed & panel:
        raise ValueError("heldout200 must select 200 unambiguous scored IDs")
    for score in (base, candidate):
        for name, expected in (("train_rows.jsonl", fixed), ("heldout_rows.jsonl", panel)):
            if ids(score / name, len(expected)) != expected:
                raise ValueError(f"{score.name}/{name}: scored IDs do not match review inputs")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--int4-score", type=Path, required=True)
    parser.add_argument("--clipped-score", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=HERE / "work" / "scores" / "bpb-comparison.json")
    args = parser.parse_args()

    try:
        verify_pairing(args.int4_score, args.clipped_score)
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
