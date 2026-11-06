#!/usr/bin/env python3
"""Aggregate blinded deterministic G2-B coherence and greedy repetition ratings."""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

MODEL_SEEDS = (1996, 1997)
CHECKPOINTS = (
    "sft_update_0320",
    "sft_update_0640",
    "sft_update_0960",
    "sft_update_1280",
)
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
    parser.add_argument("--ratings", type=Path, required=True,
                        help="one blind rating record per prompt, training seed, and selected checkpoint")
    parser.add_argument("--round", type=int, choices=(1, 2), default=1,
                        help="initial rating round or the mandated blind reread")
    args = parser.parse_args()

    try:
        panel = read_jsonl(args.panel)
        panel_ids = [row.get("id") for row in panel]
        if len(panel_ids) != 20 or any(not isinstance(item, str) for item in panel_ids) or len(set(panel_ids)) != 20:
            raise ValueError("panel must contain exactly 20 uniquely identified gate prompts")
        allowed = set(panel_ids)
        ratings = read_jsonl(args.ratings)
        records: dict[tuple[int, str, str], dict] = {}
        checkpoints_by_seed: dict[int, set[str]] = {seed: set() for seed in MODEL_SEEDS}

        for row in ratings:
            prompt_id = row.get("prompt_id")
            seed = row.get("model_seed")
            checkpoint = row.get("checkpoint_id")
            primary_answer = row.get("primary_answer")
            greedy_answer = row.get("greedy_secondary_answer")
            if prompt_id not in allowed:
                raise ValueError(f"rating references unknown gate prompt {prompt_id!r}")
            if seed not in MODEL_SEEDS:
                raise ValueError("each rating needs model_seed 1996 or 1997")
            if checkpoint not in CHECKPOINTS:
                raise ValueError(f"checkpoint_id must be one of {', '.join(CHECKPOINTS)}")
            if not isinstance(primary_answer, str) or not isinstance(greedy_answer, str):
                raise ValueError("each rating needs primary_answer and greedy_secondary_answer text")

            key = (seed, checkpoint, prompt_id)
            if key in records:
                raise ValueError(f"duplicate rating key for {prompt_id}, seed {seed}, checkpoint {checkpoint}")
            checkpoints_by_seed[seed].add(checkpoint)
            c = boolean(row, "claude_coherent")
            g = boolean(row, "gpt_coherent")
            lead = boolean(row, "lead_coherent", required=False)
            if c != g and lead is None:
                raise ValueError(f"Lead adjudication is required for disagreement on {prompt_id}, seed {seed}")
            final = c if c == g else (int(c) + int(g) + int(lead) >= 2)
            total, repeated, share, severe = repeated_windows(greedy_answer)
            records[key] = {
                "prompt_id": prompt_id,
                "model_seed": seed,
                "checkpoint_id": checkpoint,
                "primary_answer": primary_answer,
                "greedy_secondary_answer": greedy_answer,
                "primary_coherent_final": bool(final),
                "greedy_answer_word_windows": total,
                "greedy_repeated_4gram_windows": repeated,
                "greedy_repeated_4gram_share": share,
                "greedy_severe_repetition": severe,
            }

        summaries = {}
        for seed in MODEL_SEEDS:
            checkpoints = checkpoints_by_seed[seed]
            if len(checkpoints) != 1:
                raise ValueError(f"model seed {seed}: provide exactly one DEV-selected checkpoint")
            checkpoint = next(iter(checkpoints))
            rows = [records[(seed, checkpoint, prompt_id)] for prompt_id in panel_ids
                    if (seed, checkpoint, prompt_id) in records]
            counts = Counter(row["prompt_id"] for row in rows)
            if set(counts) != allowed or any(counts[prompt_id] != 1 for prompt_id in panel_ids):
                raise ValueError(f"model seed {seed}, checkpoint {checkpoint}: expected one primary rating per gate prompt")

            source_rows = [row for row in ratings
                           if row.get("model_seed") == seed and row.get("checkpoint_id") == checkpoint]
            source_by_prompt = {row["prompt_id"]: row for row in source_rows}
            left = [boolean(source_by_prompt[prompt_id], "claude_coherent") for prompt_id in panel_ids]
            right = [boolean(source_by_prompt[prompt_id], "gpt_coherent") for prompt_id in panel_ids]
            kappa = cohen_kappa(left, right)
            reliability_pass = kappa is not None and kappa >= KAPPA_FLOOR
            coherent_by_prompt = {row["prompt_id"]: row["primary_coherent_final"] for row in rows}
            coherent_prompts = sum(coherent_by_prompt.values())
            severe_greedy = sum(row["greedy_severe_repetition"] for row in rows)
            summaries[str(seed)] = {
                "checkpoint_id": checkpoint,
                "initial_claude_gpt_coherence_pairs": len(left),
                "cohen_kappa": kappa,
                "kappa_floor": KAPPA_FLOOR,
                "reliability_cleared": reliability_pass,
                "reread_required": args.round == 1 and not reliability_pass,
                "reliability_hold": args.round == 2 and not reliability_pass,
                "coherent_primary_prompts": coherent_prompts if reliability_pass else None,
                "primary_gate_pass": coherent_prompts >= 10 if reliability_pass else None,
                "coherent_by_prompt": coherent_by_prompt if reliability_pass else None,
                "greedy_severe_repetition_outputs": severe_greedy,
                "greedy_repetition_pass": severe_greedy <= 2,
                "prompt_scores": rows,
            }

        reliable = all(summaries[str(seed)]["reliability_cleared"] for seed in MODEL_SEEDS)
        gate_pass = None if not reliable else all(summaries[str(seed)]["primary_gate_pass"] for seed in MODEL_SEEDS)
        summary = {
            "schema": "tensor64-g2b-blind-score-summary-v2",
            "rating_round": args.round,
            "reliability_cleared_for_both_seeds": reliable,
            "reread_required_for_seeds": [str(seed) for seed in MODEL_SEEDS
                                            if summaries[str(seed)]["reread_required"]],
            "reliability_hold_for_seeds": [str(seed) for seed in MODEL_SEEDS
                                            if summaries[str(seed)]["reliability_hold"]],
            "primary_gate_pass_both_seeds": gate_pass,
            "by_model_seed": summaries,
            "primary_protocol": "one deterministic trajectory per prompt, selected checkpoint, and training seed",
            "stochastic_seed_arrays_used_for_primary": False,
        }
        print(json.dumps(summary, ensure_ascii=False, separators=(",", ":")))
        return 0
    except (OSError, ValueError) as exc:
        print(f"score_g2b: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
