#!/usr/bin/env python3
"""Aggregate blinded G2-B coherence ratings and score repeated four-word windows."""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

MODEL_SEEDS = (1996, 1997)
KAPPA_FLOOR = 0.60
WORD = re.compile(r"[\w]+", re.UNICODE)


def read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no}: invalid JSON: {exc.msg}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}:{line_no}: each line must be an object")
            rows.append(row)
    return rows


def repeated_windows(answer: str) -> tuple[int, int, float, bool]:
    words = [match.group(0).casefold() for match in WORD.finditer(answer)]
    windows = [tuple(words[i:i + 4]) for i in range(max(0, len(words) - 3))]
    total = len(windows)
    repeated = total - len(set(windows))
    share = repeated / total if total else 0.0
    return total, repeated, share, share >= 0.50


def cohen_kappa(left: list[bool], right: list[bool]) -> float | None:
    if len(left) != len(right) or not left:
        return None
    n = len(left)
    observed = sum(a == b for a, b in zip(left, right)) / n
    left_yes = sum(left) / n
    right_yes = sum(right) / n
    expected = left_yes * right_yes + (1 - left_yes) * (1 - right_yes)
    if expected == 1.0:
        return None
    return (observed - expected) / (1 - expected)


def boolean(row: dict, key: str, required: bool = True) -> bool | None:
    value = row.get(key)
    if value is None and not required:
        return None
    if type(value) is not bool:
        raise ValueError(f"rating field {key!r} must be a JSON boolean")
    return value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, required=True, help="gate_panel.jsonl")
    parser.add_argument("--ratings", type=Path, required=True, help="blind ratings JSONL; one record per generated output")
    parser.add_argument("--round", type=int, choices=(1, 2), default=1, help="initial rating round or the mandated blind reread")
    args = parser.parse_args()

    try:
        panel = read_jsonl(args.panel)
        panel_ids = [row.get("id") for row in panel]
        if len(panel_ids) != 20 or any(not isinstance(item, str) for item in panel_ids) or len(set(panel_ids)) != 20:
            raise ValueError("panel must contain exactly 20 uniquely identified gate prompts")
        allowed = set(panel_ids)
        ratings = read_jsonl(args.ratings)
        records: dict[tuple, dict] = {}
        k_left: list[bool] = []
        k_right: list[bool] = []
        per_seed: dict[int, dict[str, list[dict]]] = {seed: {"sampled": [], "greedy": []} for seed in MODEL_SEEDS}
        for row in ratings:
            prompt_id = row.get("prompt_id")
            seed = row.get("model_seed")
            mode = row.get("decode_mode")
            answer = row.get("answer")
            if prompt_id not in allowed:
                raise ValueError(f"rating references unknown gate prompt {prompt_id!r}")
            if seed not in MODEL_SEEDS or mode not in ("sampled", "greedy") or not isinstance(answer, str):
                raise ValueError("each rating needs model_seed 1996/1997, decode_mode sampled/greedy, and answer text")
            sample_index = row.get("sample_index", 0 if mode == "greedy" else None)
            if mode == "sampled" and (type(sample_index) is not int or sample_index not in range(5)):
                raise ValueError("sampled ratings need sample_index 0–4")
            if mode == "greedy" and sample_index != 0:
                raise ValueError("greedy ratings use sample_index 0")
            key = (seed, mode, prompt_id, sample_index)
            if key in records:
                raise ValueError(f"duplicate rating key for {prompt_id}, seed {seed}, {mode}, sample {sample_index}")
            c = boolean(row, "claude_coherent")
            g = boolean(row, "gpt_coherent")
            lead = boolean(row, "lead_coherent", required=False)
            if c != g and lead is None:
                raise ValueError(f"Lead adjudication is required for disagreement on {prompt_id}, seed {seed}, {mode}, sample {sample_index}")
            final = c if c == g else (int(c) + int(g) + int(lead) >= 2)
            total, repeated, share, severe = repeated_windows(answer)
            record = {"prompt_id": prompt_id, "model_seed": seed, "decode_mode": mode,
                      "sample_index": sample_index, "coherence_final": bool(final),
                      "answer_word_windows": total, "repeated_4gram_windows": repeated,
                      "repeated_4gram_share": share, "severe_repetition": severe}
            records[key] = record
            per_seed[seed][mode].append(record)
            if mode == "sampled":
                k_left.append(c)
                k_right.append(g)

        summaries = {}
        for seed in MODEL_SEEDS:
            sampled = per_seed[seed]["sampled"]
            greedy = per_seed[seed]["greedy"]
            sample_counts = Counter(row["prompt_id"] for row in sampled)
            greedy_counts = Counter(row["prompt_id"] for row in greedy)
            if set(sample_counts) != allowed or any(sample_counts[prompt_id] != 5 for prompt_id in panel_ids):
                raise ValueError(f"model seed {seed}: expected five sampled outputs for every gate prompt")
            if set(greedy_counts) != allowed or any(greedy_counts[prompt_id] != 1 for prompt_id in panel_ids):
                raise ValueError(f"model seed {seed}: expected one greedy output for every gate prompt")
            coherent_per_prompt = {}
            for prompt_id in panel_ids:
                count = sum(row["coherence_final"] for row in sampled if row["prompt_id"] == prompt_id)
                coherent_per_prompt[prompt_id] = {"coherent_samples": count, "prompt_coherent": count >= 3}
            coherent_prompts = sum(value["prompt_coherent"] for value in coherent_per_prompt.values())
            severe_greedy = sum(row["severe_repetition"] for row in greedy)
            summaries[str(seed)] = {
                "sampled_coherent_prompts": coherent_prompts,
                "sampled_gate_pass": coherent_prompts >= 10,
                "coherent_by_prompt": coherent_per_prompt,
                "greedy_severe_repetition_outputs": severe_greedy,
                "greedy_repetition_pass": severe_greedy <= 2,
                "greedy_output_scores": [row for row in greedy],
            }

        kappa = cohen_kappa(k_left, k_right)
        reliability_pass = kappa is not None and kappa >= KAPPA_FLOOR
        summary = {
            "schema": "tensor64-g2b-blind-score-summary-v1",
            "rating_round": args.round,
            "initial_claude_gpt_coherence_pairs": len(k_left),
            "cohen_kappa": kappa,
            "kappa_floor": KAPPA_FLOOR,
            "reliability_cleared": reliability_pass,
            "reread_required": args.round == 1 and not reliability_pass,
            "reliability_hold": args.round == 2 and not reliability_pass,
            "sampled_primary_interpretable": reliability_pass,
            "by_model_seed": summaries,
            "output_repetition_scores": [row for seed in MODEL_SEEDS for mode in ("sampled", "greedy") for row in per_seed[seed][mode]],
        }
        if not reliability_pass:
            for seed in MODEL_SEEDS:
                summaries[str(seed)]["sampled_gate_pass"] = None
        print(json.dumps(summary, ensure_ascii=False, separators=(",", ":")))
        return 0
    except (OSError, ValueError) as exc:
        print(f"score_g2b: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
