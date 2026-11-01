#!/usr/bin/env python3
"""CPU-only guard tests for private generation audit."""
import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sco339_text_repetition_audit_v1 import repetition_rate, audit


def fixture():
    rows = []
    for i in range(20):
        for cond in ("greedy", "temperature_0.7"):
            rows.append({
                "prompt_id": f"p{i:02d}",
                "condition": cond,
                "ended_eos": False,
                "token_ids": [1, 2, 3, 4, 1, 2, 3, 4],
                "text": "é 🎮",
            })
    return {"arm": "CE", "label": "UNCLEAN", "max_new_tokens": 128,
            "results": rows}


class RepetitionAuditTests(unittest.TestCase):
    def test_repetition_is_exact_window_fraction(self):
        self.assertEqual(repetition_rate([1, 2, 3]), 0.0)
        self.assertEqual(repetition_rate([1, 2, 3, 4]), 0.0)
        self.assertAlmostEqual(repetition_rate([1, 2, 3, 4, 1, 2, 3, 4]), 1 / 5)

    def test_complete_utf8_panel(self):
        result = audit(fixture(), "a" * 64)
        self.assertEqual(result["prompts"], 20)
        self.assertEqual(result["by_condition"]["greedy"]["samples"], 20)
        self.assertAlmostEqual(result["by_condition"]["greedy"]["mean_4gram_repetition_fraction"], .2)
        self.assertNotIn("results", result)
        self.assertNotIn("é 🎮", str(result))
        self.assertNotIn("p00", str(result))

    def test_invalid_partial_duplicate_tokens_and_label(self):
        source = fixture()
        bad = copy.deepcopy(source)
        bad["results"].pop()
        with self.assertRaises(ValueError):
            audit(bad, "a" * 64)
        bad = copy.deepcopy(source)
        bad["results"][1]["condition"] = "greedy"
        with self.assertRaises(ValueError):
            audit(bad, "a" * 64)
        bad = copy.deepcopy(source)
        bad["results"][0]["token_ids"] = [True, 2, 3]
        with self.assertRaises(ValueError):
            audit(bad, "a" * 64)
        bad = copy.deepcopy(source)
        bad["label"] = "CLEAN"
        with self.assertRaises(ValueError):
            audit(bad, "a" * 64)


if __name__ == "__main__":
    unittest.main()
