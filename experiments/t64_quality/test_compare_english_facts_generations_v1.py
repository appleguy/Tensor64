"""Pure CPU regression tests for fail-closed English/facts output comparisons."""
from __future__ import annotations

from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from experiments.t64_quality.compare_english_facts_generations_v1 import compare


def fake_receipt(checkpoint: str) -> dict:
    return {
        "checkpoint_sha256": checkpoint, "seed": 1996,
        "temperature": 0.7, "top_k": 40, "max_new_tokens": 128,
        "n_prompts": 2, "locked_full_48x128_complete": False,
    }


def fake_row() -> dict:
    return {
        "id": "EF128-001", "prompt": "What is gravity?",
        "expected_reference": "Attractive interaction between masses",
        "seed": 1996, "continuation": "An example answer",
        "tokens_generated": 128, "stop_reason": "length",
    }


class EnglishFactsPairTests(TestCase):
    def test_historical_two_prompt_comparison_never_promoted(self):
        r1, r2 = fake_receipt("a" * 64), fake_receipt("b" * 64)
        rows = [fake_row(), {**fake_row(), "id": "EF128-002", "seed": 2996}]
        with patch("experiments.t64_quality.compare_english_facts_generations_v1.load_receipt",
                   side_effect=[(r1, rows), (r2, rows)]), \
             patch("experiments.t64_quality.compare_english_facts_generations_v1.sha",
                   return_value="f" * 64):
            result = compare(Path("left"), Path("right"))
        self.assertEqual(result["n_prompts"], 2)
        self.assertTrue(result["historical_smoke_only"])
        self.assertFalse(result["can_promote_model_quality"])
        self.assertIsNone(result["rows"][0]["human_factual_comparison"])

    def test_prompt_seed_or_checkpoint_mismatch_halts(self):
        r1, r2 = fake_receipt("a" * 64), fake_receipt("b" * 64)
        row = fake_row()
        with patch("experiments.t64_quality.compare_english_facts_generations_v1.load_receipt",
                   side_effect=[(r1, [row]), (r2, [{**row, "seed": 1997}])]):
            with self.assertRaises(RuntimeError):
                compare(Path("left"), Path("right"))
        with patch("experiments.t64_quality.compare_english_facts_generations_v1.load_receipt",
                   side_effect=[(r1, [row]), (r1, [row])]):
            with self.assertRaises(RuntimeError):
                compare(Path("left"), Path("right"))
