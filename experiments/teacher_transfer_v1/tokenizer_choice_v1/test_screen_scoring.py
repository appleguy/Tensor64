#!/usr/bin/env python3
import unittest
from experiments.teacher_transfer_v1.tokenizer_choice_v1.screen_scoring_harness import (
    extract_answer, validate_response, create_blind_bundle, paired_cluster_bootstrap
)

class TestScreenScoring(unittest.TestCase):
    def test_extract_answer(self):
        raw = "<think>Pondering...</think>The final answer is 42."
        self.assertEqual(extract_answer(raw), "The final answer is 42.")
        
        reasoning_only = "<think>Only thinking</think>"
        self.assertEqual(extract_answer(reasoning_only, is_reasoning_only=True), "<think>Only thinking</think>")

    def test_validate_response(self):
        ascii_text = "This is a clean ASCII string response with proper termination."
        res = validate_response(ascii_text)
        self.assertTrue(res["is_ascii"])
        self.assertTrue(res["has_stop"])
        
        unicode_text = "This contains non-ASCII: café"
        res_uni = validate_response(unicode_text)
        self.assertFalse(res_uni["is_ascii"])

    def test_blind_bundle_and_bootstrap(self):
        records = [
            {"teacher_id": "T1", "prompt_id": "p1", "text": "ans1"},
            {"teacher_id": "T2", "prompt_id": "p2", "text": "ans2"},
        ]
        bundle, key = create_blind_bundle(records, seed=123)
        self.assertEqual(len(bundle), 2)
        self.assertNotIn("teacher_id", bundle[0])
        self.assertIn("blind_0001", key)
        
        # Paired bootstrap
        a = [1.0, 1.0, 0.0, 1.0, 1.0] * 10
        b = [0.0, 1.0, 0.0, 0.0, 1.0] * 10
        boot = paired_cluster_bootstrap(a, b, n_bootstrap=200, seed=42)
        self.assertIn("mean_diff", boot)
        self.assertIn("ci_95", boot)

if __name__ == "__main__":
    unittest.main()
