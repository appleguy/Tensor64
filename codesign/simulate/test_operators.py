"""Operator rules on small ONNX graphs, and a planner file with missing kernels. Needs onnx and networkx (the Keras env)."""
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1])]
import any_work
import operators


class Rules(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records, cls.unknown = operators.describe(any_work.load("scaled:gdn2"))

    def one(self, kind):
        return next(r for r in self.records if r["kind"] == kind)

    def test_every_operator_has_a_rule(self):
        self.assertEqual(self.unknown, [])

    def test_recurrent_step_follows_the_prompt_in_small_parts(self):
        step = self.one("recurrent step")
        self.assertEqual((step["order"], step["parts"], step["state"]["values"]), ("prompt", 64, 8 * 64 * 64))
        self.assertEqual(2 * step["state"]["values"] // step["parts"], 1024)

    def test_short_convolution_runs_together_with_a_fixed_ring(self):
        row = self.one("short convolution")
        self.assertEqual((row["order"], row["state"]["kind"]), ("any", "fixed"))

    def test_history_grows_and_a_ring_does_not(self):
        short, long = (operators.states(self.records, n) for n in (16, 32))
        grown = {name for name in short if long[name] != short[name]}
        self.assertTrue(grown and all(name.endswith(".history") for name in grown))

    def test_tied_table_is_one_weight(self):
        self.assertEqual(list(operators.weights(self.records)).count("vocab"), 1)

    def test_missing_kernels_are_named_and_their_bytes_kept(self):
        work, missing = any_work.planner_work(self.records, {"q8 matrix 512x512, 1 positions": {"event": {"us": 100.}}})
        self.assertIn("gdn2 step 8x64", missing)
        self.assertNotIn("q8 matrix 512x512", missing)
        stored = sum(r["work"] for r in self.records if r["matrices"]) * 136 // 128
        self.assertEqual(sum(b["bytes"] for s in work["stages"] for b in s["blocks"]), stored)


if __name__ == "__main__":
    unittest.main()
