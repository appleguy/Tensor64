#!/usr/bin/env python3
"""Pure-math paired English-first tokenizer candidate comparison tests."""
from __future__ import annotations
import unittest
from compare_english_sft_tokenizers_v1 import (
    percentile, relative_token_change_ci, FIXTURES)

class EnglishTokenizerCompareTests(unittest.TestCase):
    def test_fixed_percentile(self):
        self.assertEqual(percentile([20, 5, 10, 40], .5), 10)
        self.assertEqual(percentile([20, 5, 10, 40], .95), 20)
    def test_confidence_interval_exact_identical(self):
        self.assertEqual(relative_token_change_ci([4, 15, 20], [4, 15, 20], 20), [0, 0])
    def test_confidence_interval_uniform_ten_percent(self):
        lo, hi = relative_token_change_ci([100, 200, 300], [110, 220, 330], 40)
        self.assertAlmostEqual(lo, 10.0)
        self.assertAlmostEqual(hi, 10.0)
    def test_mismatched_length_rejected(self):
        with self.assertRaises(ValueError):
            relative_token_change_ci([1, 2],[1])
    def test_non_language_and_control_representability_fixtures_retained(self):
        self.assertIn("<think>", FIXTURES["thinking_delimiters_as_bytes"])
        self.assertIn("<|im_start|>", FIXTURES["role_delimiters_as_bytes"])
        self.assertIn("**", FIXTURES["markdown"])
        self.assertIn("中文", FIXTURES["unicode_fallback"])

if __name__ == "__main__":
    unittest.main()
