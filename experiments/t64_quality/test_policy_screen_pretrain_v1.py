"""CPU tests: pretraining policy screen (no math/code/non-English) and the refined_v3 exclusion-list merge."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from experiments.t64_quality import policy_screen_pretrain_v1 as P
from experiments.t64_quality.locked_eval_exclusion_sampler_v1 import merge_policy_exclusions, sha

PROSE = ("The river flows slowly through the old town, and the people who live there have fished in it for "
         "generations. In the summer the children swim near the bridge while their parents sell bread and fruit "
         "at the market. It was a quiet place that had not changed much since the war, and they were proud of it. ") * 3


def rs(t):
    return P.reasons(P.features(t))


class PolicyScreen(unittest.TestCase):
    def test_natural_prose_kept(self):
        self.assertEqual(rs(PROSE), [])

    def test_math_excluded(self):
        self.assertIn("math_latex_or_symbols", rs(PROSE + " $x^2 + y^2 = z^2$ \\frac{a}{b} \\sqrt{2} \\alpha"))
        self.assertTrue(rs("Solve the equation 3 + 4 = 7, then 2 * 6 = 12, 9 + 1 = 10, 5 + 5 = 10, 1 + 2 = 3, 8 + 8 = 16, "
                           "7 + 7 = 14, 6 + 6 = 12 and the quadratic polynomial in algebra and calculus. " * 2))

    def test_code_excluded(self):
        code = "def f(x):\n    return x;\nimport os\n#include <stdio.h>\nfunction() { var a = 1; }\n" * 4
        self.assertIn("code_or_markup", rs(PROSE + code))

    def test_non_english_excluded(self):
        self.assertTrue(rs("Der Hund ist nicht in dem Haus und die Katze ist mit der Frau von dem Mann auf dem Tisch. " * 5))
        self.assertTrue(rs("Привет мир это текст на русском языке " * 8))

    def test_merge_policy_exclusions_fail_closed(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "l.json"
            man = "m" * 64
            body = {"schema": "t64-policy-exclusion-list-v1", "corpus_manifest_sha256": man,
                    "train": {"general": ["a" * 64]}, "val": {"general": ["b" * 64]}}
            p.write_text(json.dumps(body))
            base = {"train": {"general": {"c" * 64}, "reasoning": set()}, "val": {"general": set(), "reasoning": set()}}
            out = merge_policy_exclusions(base, p, sha(p), man)
            self.assertEqual(out["train"]["general"], {"a" * 64, "c" * 64})
            self.assertEqual(base["train"]["general"], {"c" * 64})  # input not mutated
            with self.assertRaises(RuntimeError):
                merge_policy_exclusions(base, p, "0" * 64, man)
            with self.assertRaises(RuntimeError):
                merge_policy_exclusions(base, p, sha(p), "x" * 64)
            body["train"]["reasoning"] = []
            p.write_text(json.dumps(body))
            with self.assertRaises(RuntimeError):
                merge_policy_exclusions(base, p, sha(p), man)


if __name__ == "__main__":
    unittest.main()
