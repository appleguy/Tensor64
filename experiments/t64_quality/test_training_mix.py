"""CPU-only tests for fixed-budget facts-family sampling weights."""

import math
import unittest

from experiments.t64_quality.training_mix import apply_fact_exposure_multiplier


class FactExposureTests(unittest.TestCase):
    def test_triples_normalized_facts_share_and_preserves_other_ratios(self):
        base = {"general": 0.78, "simplewiki": 0.06, "facts": 0.16}
        adjusted, report = apply_fact_exposure_multiplier(base, 3.0)
        self.assertEqual(base, {"general": 0.78, "simplewiki": 0.06, "facts": 0.16})
        shares = report["effective_family_token_shares"]
        self.assertAlmostEqual(shares["facts"], 0.48)
        self.assertAlmostEqual(shares["general"], 0.4828571428571429)
        self.assertAlmostEqual(shares["simplewiki"], 0.037142857142857144)
        self.assertAlmostEqual(sum(shares.values()), 1.0)
        self.assertAlmostEqual(shares["facts"] / report["base_family_token_shares"]["facts"], 3.0)
        self.assertAlmostEqual(adjusted["general"] / adjusted["simplewiki"], 0.78 / 0.06)

    def test_multiplier_requires_fact_and_other_family(self):
        for mix in ({"general": 1.0}, {"facts": 1.0}):
            with self.subTest(mix=mix), self.assertRaises(ValueError):
                apply_fact_exposure_multiplier(mix, 3.0)

    def test_rejects_nonfinite_or_impossible_multiplier(self):
        base = {"general": 0.78, "simplewiki": 0.06, "facts": 0.16}
        for mult in (0.0, -1.0, float("nan"), float("inf"), 6.25):
            with self.subTest(mult=mult), self.assertRaises(ValueError):
                apply_fact_exposure_multiplier(base, mult)


if __name__ == "__main__":
    unittest.main()
