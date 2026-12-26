import math
import unittest

import numpy as np

from training.route_utilization import summarize


class RouteUtilizationTest(unittest.TestCase):
    def test_uniform_and_concentrated_visits(self):
        ema = np.full((15, 4), 0.25)
        offsets = np.zeros_like(ema, dtype=np.float32)
        ema[8] = [0.75, 0, 0.25, 0.001]
        offsets[8, :2] = [-0.7, 0.7]
        report = summarize(ema, offsets, 0.7)
        self.assertEqual(report["metric_kind"], "training_selection_ema")
        self.assertEqual((report["worst_site"], report["worst_expert"]), (8, 0))
        self.assertEqual(report["offset_clamp_hits"], 2)
        self.assertEqual(report["visits"][0]["effective_experts"], 4)
        row = report["visits"][8]
        self.assertEqual((row["pass_index"], row["bank_index"]), (1, 3))
        self.assertAlmostEqual(row["peak_over_mean"], 3 / 1.001)
        self.assertAlmostEqual(row["ema_mass"], 1.001)
        self.assertAlmostEqual(row["near_zero_mass"], 0.001 / 1.001)
        self.assertEqual(row["near_zero_expert_share"], 0.5)
        self.assertEqual(row["offset_clamped_experts"], [0, 1])
        self.assertLess(row["effective_experts"], 2)

    def test_zero_entries_have_no_entropy(self):
        ema = np.tile([0, 1], (15, 1))
        row = summarize(ema, np.zeros_like(ema), 0.1)["visits"][0]
        self.assertEqual(row["effective_experts"], 1)
        self.assertEqual(row["near_zero_mass"], 0)
        self.assertEqual(row["near_zero_expert_share"], 0.5)

    def test_reject_invalid_shape_ema_and_clamp(self):
        ema = np.full((15, 4), 0.25)
        offsets = np.zeros_like(ema)
        with self.assertRaisesRegex(ValueError, "matching"):
            summarize(ema, offsets[:, :2], 0.7)
        offsets[0, 1] = 0.7
        with self.assertRaisesRegex(ValueError, "wrong resolved clamp"):
            summarize(ema, offsets, 0.1)
        for bad_load in ([-1, 0, 0, 1], [0, 0, 0, 0], [math.nan, 1, 0, 0]):
            with self.subTest(load=bad_load), self.assertRaisesRegex(ValueError, "invalid EMA"):
                ema[0] = bad_load
                summarize(ema, offsets, 0.7)
