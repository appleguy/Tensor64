#!/usr/bin/env python3
"""SHA-verified comparison of two locked English/facts generation receipts.

No inference, no training, no automated truth grading. Historical CPU smoke
comparison stays explicitly non-promotable; matched quality promotion requires
complete 48×128 records AND separately completed human factual review.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.t64_quality.eval_english_facts_checkpoint_v1 import (
    EXPECTED_EVAL_SHA, EXPECTED_TOK_SHA,
)


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_receipt(root: Path) -> tuple[dict, list[dict]]:
    if root.is_symlink() or not root.is_dir():
        raise ValueError("Missing real evaluation directory")
    receipt_file, data_file = root / "receipt.json", root / "full_generations.jsonl"
    if any(not p.is_file() or p.is_symlink() for p in (receipt_file, data_file)):
        raise ValueError("Missing immutable evaluation receipt or outputs")
    report = json.loads(receipt_file.read_text(encoding="utf-8"))
    if (report["schema"] != "t64-english-facts-8k-bpe-generation-v2"
            or report["fixture_sha256"] != EXPECTED_EVAL_SHA
            or report["tokenizer_sha256"] != EXPECTED_TOK_SHA
            or report["evaluation_jsonl_sha256"] != sha(data_file)
            or report["seed"] != 1996 or report["temperature"] != 0.7
            or report["top_k"] != 40
            or report["auto_factual_accuracy_claimed"] is not False):
        raise RuntimeError("Untrusted, changed or incomparable output receipt")
    items = [json.loads(line) for line in data_file.read_text(encoding="utf-8").splitlines() if line]
    if len(items) != report["n_prompts"]:
        raise RuntimeError("Incomplete or truncated output list")
    if any(i["tokens_generated"] < 0 or i["tokens_generated"] > report["max_new_tokens"] for i in items):
        raise RuntimeError("Generated tokens exceed recorded cap")
    if report["locked_full_48x128_complete"] != (
        len(items) == 48 and report["max_new_tokens"] == 128 and not report["smoke_only"]
    ):
        raise RuntimeError("Receipt overstates locked test completeness")
    if len(set(i["id"] for i in items)) != len(items):
        raise RuntimeError("Duplicate prompt ID")
    return report, items


def compare(left: Path, right: Path) -> dict:
    a, left_rows = load_receipt(left)
    b, right_rows = load_receipt(right)
    if a["checkpoint_sha256"] == b["checkpoint_sha256"]:
        raise RuntimeError("Comparing identical checkpoints is not matched-model A/B")
    if any(a[k] != b[k] for k in ("seed", "temperature", "top_k", "max_new_tokens", "n_prompts")):
        raise RuntimeError("Evaluation protocol mismatch")
    if [r["id"] for r in left_rows] != [r["id"] for r in right_rows]:
        raise RuntimeError("Different prompt order")
    if any(x["prompt"] != y["prompt"] or x["seed"] != y["seed"] for x,y in zip(left_rows,right_rows)):
        raise RuntimeError("Prompt content or generation seed mismatch")
    rows = [{
        "id": x["id"], "question": x["prompt"], "expected": x["expected_reference"],
        "left": {"continuation": x["continuation"], "tokens": x["tokens_generated"],
                 "stop": x["stop_reason"]},
        "right": {"continuation": y["continuation"], "tokens": y["tokens_generated"],
                  "stop": y["stop_reason"]},
        "human_factual_comparison": None,
        "human_instruction_comparison": None,
    } for x,y in zip(left_rows, right_rows)]
    full = bool(a["locked_full_48x128_complete"] and b["locked_full_48x128_complete"])
    return {
        "schema": "t64-English-facts-generation-paired-compare-v1",
        "left_checkpoint_sha256": a["checkpoint_sha256"],
        "right_checkpoint_sha256": b["checkpoint_sha256"],
        "left_receipt_sha256": sha(left/"receipt.json"),
        "right_receipt_sha256": sha(right/"receipt.json"),
        "fixture_sha256": EXPECTED_EVAL_SHA,
        "tokenizer_sha256": EXPECTED_TOK_SHA,
        "n_prompts": len(rows),
        "tokens_per_response_cap": a["max_new_tokens"],
        "locked_full_48x128_comparison": full,
        "human_factual_review_completed": False,
        "can_promote_model_quality": False,
        "historical_smoke_only": not full,
        "rows": rows,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--left", type=Path, required=True)
    p.add_argument("--right", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists() or args.output.is_symlink() or not args.output.parent.is_dir():
        raise FileExistsError("Require nonexistent output and existing parent")
    result = compare(args.left, args.right)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="rows"}, indent=2))


if __name__ == "__main__":
    main()
