#!/usr/bin/env python3
"""CPU-only source-hashed generation repetition audit. No semantic quality claims.

Only aggregate metrics leave the private directory. Reject malformed or
partially populated prompt panels rather than silently accepting them.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics


CONDITIONS = ("greedy", "temperature_0.7")


def repetition_rate(ids: list[int], width: int = 4) -> float:
    if len(ids) < width:
        return 0.0
    grams = [tuple(ids[i:i + width]) for i in range(len(ids) - width + 1)]
    return 1.0 - len(set(grams)) / len(grams)


def audit(data: dict, source_sha256: str, expected_arm: str = "CE") -> dict:
    if data.get("arm") != expected_arm or data.get("label") != "UNCLEAN":
        raise ValueError("model arm or data-contamination label mismatch")
    if data.get("max_new_tokens") != 128:
        raise ValueError("unexpected generation cap")
    rows = data.get("results")
    if not isinstance(rows, list) or len(rows) != 40:
        raise ValueError("expected complete 20 prompts x 2 conditions panel")
    seen = set()
    metrics = {c: {"rates": [], "eos": 0, "tokens": [], "severe": 0}
               for c in CONDITIONS}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("malformed sample row")
        pid, cond = row.get("prompt_id"), row.get("condition")
        if not isinstance(pid, str) or not pid or cond not in CONDITIONS:
            raise ValueError("bad prompt/condition")
        identity = (pid, cond)
        if identity in seen:
            raise ValueError("repeated prompt and sampling condition")
        seen.add(identity)
        ids = row.get("token_ids")
        if not isinstance(ids, list) or not (1 <= len(ids) <= 128):
            raise ValueError("invalid generation length")
        if any(type(token) is not int or not 0 <= token < 16384 for token in ids):
            raise ValueError("invalid student token id")
        if type(row.get("ended_eos")) is not bool:
            raise ValueError("invalid EOS flag")
        if not isinstance(row.get("text"), str):
            raise ValueError("missing UTF8 decoded text")
        rate = repetition_rate(ids, 4)
        entry = metrics[cond]
        entry["rates"].append(rate)
        entry["eos"] += int(row["ended_eos"])
        entry["tokens"].append(len(ids))
        entry["severe"] += int(rate >= 0.5)
    pids = {pid for pid, _ in seen}
    if len(pids) != 20 or any((pid, c) not in seen for pid in pids for c in CONDITIONS):
        raise ValueError("not a fully paired generation panel")
    out = {
        "schema": "tensor64-sco339-private-generation-token-repetition-audit-v1",
        "evidence": f"ACTUAL_16K_STUDENT_{expected_arm}_UNCLEAN_STAGE_A_GENERATION",
        "input_sha256": source_sha256,
        "arm": expected_arm,
        "prompts": len(pids),
        "sample_conditions": list(CONDITIONS),
        "not_independent_coherence_factuality_or_persona_scoring": True,
        "no_raw_text_or_per_prompt_data_emitted": True,
        "repetition_definition": "1 - distinct emitted 4-token windows / total emitted 4-token windows; 0 for under 4 tokens",
        "severe_repetition_threshold": 0.5,
        "by_condition": {},
    }
    for cond in CONDITIONS:
        x = metrics[cond]
        out["by_condition"][cond] = {
            "samples": len(x["rates"]),
            "native_eos": x["eos"],
            "mean_output_tokens": statistics.mean(x["tokens"]),
            "median_output_tokens": statistics.median(x["tokens"]),
            "mean_4gram_repetition_fraction": statistics.mean(x["rates"]),
            "median_4gram_repetition_fraction": statistics.median(x["rates"]),
            "samples_at_or_above_half_repeated_4grams": x["severe"],
        }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--expect-sha256", required=True)
    ap.add_argument("--arm", default="CE")
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    source = args.input.read_bytes()
    actual = hashlib.sha256(source).hexdigest()
    if actual != args.expect_sha256:
        raise ValueError("private input SHA mismatch; refuse unsourced stats")
    data = json.loads(source.decode("utf-8"))
    result = audit(data, actual, args.arm)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    print(json.dumps(result, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
