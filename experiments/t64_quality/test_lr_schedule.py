"""CPU-only tests for learning-rate schedule curves."""

import math
import unittest

from experiments.t64_quality.lr_schedule import lr_at


class LearningRateScheduleTests(unittest.TestCase):
    def test_cosine_default_matches_historical_curve_exactly(self):
        total, warmup, peak, floor = 100, 10, 1.0, 0.1
        for step in (0, 9, 10, 33, 55, 99):
            if step < warmup:
                expected = peak * (step + 1) / warmup
            else:
                p = (step - warmup) / max(1, total - warmup)
                expected = floor + 0.5 * (peak - floor) * (1 + math.cos(math.pi * p))
            self.assertEqual(lr_at(step, total, warmup, peak, floor), expected)

    def test_wsd_holds_peak_then_linearly_reaches_cosine_floor(self):
        at = lambda step: lr_at(step, 100, 10, 1.0, 0.1, "wsd", 0.10)
        self.assertAlmostEqual(at(0), 0.1)  # unchanged linear warmup
        self.assertEqual(at(9), 1.0)
        self.assertEqual(at(10), 1.0)
        self.assertEqual(at(89), 1.0)  # 10% cooldown starts at step 90
        self.assertEqual(at(90), 1.0)
        self.assertAlmostEqual(at(95), 0.55)
        self.assertAlmostEqual(at(99), 0.19)
        self.assertAlmostEqual(at(100), 0.1)

    def test_wsd_parameters_are_validated(self):
        for frac in (0.0, -0.1, 1.01, float("nan"), float("inf")):
            with self.subTest(frac=frac), self.assertRaises(ValueError):
                lr_at(50, 100, 10, 1.0, 0.1, "wsd", frac)
        with self.assertRaises(ValueError):
            lr_at(50, 100, 10, 1.0, 0.1, "linear")


if __name__ == "__main__":
    unittest.main()
