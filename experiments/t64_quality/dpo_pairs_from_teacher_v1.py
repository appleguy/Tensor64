#!/usr/bin/env python3
"""Convert verified teacher preference pairs to the frozen student chat/token format."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from experiments.t64_quality.dpo_utils_v1 import pair_ids, read_jsonl, sha256
from experiments.t64_quality.eval_english_facts_checkpoint_v2 import locked_tokenizer

DEFAULT_INPUT = Path("/Volumes/NVM/Tensor64-Private/working/if-constraints-v1/ifc1_artemis_v1/verified/dpo_pairs.jsonl")
DEFAULT_OUT = Path("/Volumes/NVM/Tensor64-Private/working/t64q1/dpo_smoke_20261019/teacher_pairs_15190.jsonl")
DEFAULT_TOKENIZER = REPO / "experiments/t64_quality/tokenizer.json"


def convert(source: Path, out: Path, tokenizer_path: Path = DEFAULT_TOKENIZER,
            max_new: int = 96, max_context: int = 512) -> dict:
    if not source.is_file() or source.is_symlink():
        raise FileNotFoundError(source)
    tokenizer = locked_tokenizer(tokenizer_path)
    rows = read_jsonl(source)
    accepted, counts = convert_rows(rows, tokenizer, max_new, max_context)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for row in accepted:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    report = {
        "schema": "t64-dpo-teacher-pairs-conversion-v1",
        "input_path": str(source), "input_sha256": sha256(source), "input_rows": len(rows),
        "output_path": str(out), "output_sha256": sha256(out), "output_rows": len(accepted),
        "tokenizer_path": str(tokenizer_path),
        "tokenizer_sha256": sha256(tokenizer_path), "chat_template": "User: {prompt}\\nAssistant:",
        "system_prompt_dropped": True, "response_cap_tokens": max_new,
        "over_cap_policy": "drop pair; do not truncate either response",
        "drop_counts_by_reason": dict(sorted(counts.items())),
    }
    report_path = out.with_name(out.stem + "_conversion_report.json")
    report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def convert_rows(rows: list[dict], tokenizer, max_new: int = 96,
                 max_context: int = 512) -> tuple[list[dict], Counter]:
    counts: Counter[str] = Counter()
    accepted = []
    seen = set()
    for line_number, row in enumerate(rows, 1):
        try:
            pair_id = row.get("id")
            prompt, chosen, rejected = row.get("prompt"), row.get("chosen"), row.get("rejected")
            if not isinstance(pair_id, str) or not pair_id:
                raise ValueError("missing_id")
            if pair_id in seen:
                raise ValueError("duplicate_id")
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError("missing_prompt")
            if not isinstance(chosen, str) or not isinstance(rejected, str) or not chosen.strip() or not rejected.strip():
                raise ValueError("empty_response")
            ids = pair_ids(tokenizer, prompt, chosen, rejected, max_new)
            total = max(len(ids["prompt_ids"]) + len(ids["chosen_ids"]),
                        len(ids["prompt_ids"]) + len(ids["rejected_ids"]))
            if total > max_context:
                raise ValueError("pair_over_context")
            if chosen.strip() == rejected.strip():
                raise ValueError("identical_responses")
            seen.add(pair_id)
            accepted.append({
                "id": pair_id, "prompt_id": pair_id, "prompt": prompt,
                "chosen": chosen, "rejected": rejected,
                "prompt_tokens": len(ids["prompt_ids"]),
                "chosen_tokens": len(ids["chosen_ids"]) - 1,
                "rejected_tokens": len(ids["rejected_ids"]) - 1,
                "constraints": row.get("constraints", []),
                "chosen_scores": row.get("chosen_scores"),
                "rejected_scores": row.get("rejected_scores"),
                "source": "verified_teacher_pair",
            })
        except ValueError as exc:
            reason = str(exc)
            if reason.startswith("response_over_"):
                reason = "response_over_cap"
            counts[reason] += 1
        except Exception as exc:
            counts["malformed_row"] += 1
    if len(accepted) + sum(counts.values()) != len(rows):
        raise RuntimeError("converter accounting does not sum to input rows")
    return accepted, counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    ap.add_argument("--max-new", type=int, default=96)
    ap.add_argument("--max-context", type=int, default=512)
    args = ap.parse_args()
    print(json.dumps(convert(args.input, args.out, args.tokenizer, args.max_new, args.max_context), indent=2))


if __name__ == "__main__":
    main()
