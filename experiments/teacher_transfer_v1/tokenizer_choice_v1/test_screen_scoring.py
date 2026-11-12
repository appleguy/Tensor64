#!/usr/bin/env python3
import unittest
from experiments.teacher_transfer_v1.tokenizer_choice_v1.screen_scoring_harness import (
    extract_answer, validate_response, create_blind_bundle, paired_cluster_bootstrap
)

class _Tok:
    def __init__(self, n): self.n = n
    def encode(self, text): return type("E", (), {"ids": list(range(self.n))})()

class _BadTok:
    def encode(self, text): raise RuntimeError("tokenizer failed")

class TestScreenScoring(unittest.TestCase):
    def test_extract_answer_strips_think(self):
        self.assertEqual(extract_answer("<think>Pondering...</think>The final answer is 42."), "The final answer is 42.")
        self.assertEqual(extract_answer("<think>private thought</think>42", is_reasoning_only=True), "42")
        self.assertEqual(extract_answer("<think>Only thinking</think>", is_reasoning_only=True), "")
        self.assertEqual(extract_answer("<think>cut off thinking"), "")

    def test_validate_response(self):
        txt = "This is a clean ASCII string response."
        res = validate_response(txt, _Tok(30), finished_eot=True)
        self.assertTrue(res["valid"] and res["fits_token_bounds"])
        self.assertFalse(validate_response(txt, _Tok(30), finished_eot=False)["valid"])
        self.assertFalse(validate_response("word " * 100, _Tok(100), finished_eot=False)["valid"])
        self.assertFalse(validate_response("word " * 100, _Tok(100), finished_eot=True)["valid"])
        short = validate_response("Paris.", _Tok(3), finished_eot=True)
        self.assertTrue(short["valid"] and short["below_target"] and not short["fits_token_bounds"])
        self.assertFalse(validate_response("café", _Tok(3), finished_eot=True)["valid"])
        self.assertFalse(validate_response(txt, None, finished_eot=True)["valid"])
        with self.assertRaises(RuntimeError):
            validate_response(txt, _BadTok(), finished_eot=True)

    def test_blind_bundle_and_bootstrap(self):
        records = [
            {"teacher_id": "T1", "prompt_id": "p1", "text": "ans1"},
            {"teacher_id": "T2", "prompt_id": "p2", "text": "ans2"},
        ]
        bundle, key = create_blind_bundle(records, seed=123)
        self.assertEqual(len(bundle), 2)
        self.assertNotIn("teacher_id", bundle[0])
        self.assertIn("blind_0001", key)
        
        ids = [f"p{i}" for i in range(50)]
        cl = {i: f"c{n % 10}" for n, i in enumerate(ids)}
        a = {i: [1.0, 1.0, 0.0, 1.0, 1.0][n % 5] for n, i in enumerate(ids)}
        b = {i: [0.0, 1.0, 0.0, 0.0, 1.0][n % 5] for n, i in enumerate(ids)}
        boot = paired_cluster_bootstrap(a, b, cl, n_bootstrap=500, seed=42)
        self.assertEqual(boot["n_clusters"], 10)
        self.assertAlmostEqual(boot["mean_diff"], 0.4)
        self.assertLessEqual(boot["p_value_two_sided"], 1.0)

    def test_bootstrap_identical_and_mismatch(self):
        same = {"p1": 1, "p2": 0}
        cl = {"p1": "c1", "p2": "c2"}
        r = paired_cluster_bootstrap(same, dict(same), cl, n_bootstrap=200)
        self.assertEqual((r["mean_diff"], r["p_value_two_sided"]), (0.0, 1.0))
        with self.assertRaises(ValueError):
            paired_cluster_bootstrap(same, {"p1": 1}, cl)
        with self.assertRaises(ValueError):
            paired_cluster_bootstrap(same, dict(same), {"p1": "c1"})

if __name__ == "__main__":
    unittest.main()
