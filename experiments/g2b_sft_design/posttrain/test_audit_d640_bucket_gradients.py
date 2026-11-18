import unittest

import torch

from experiments.g2b_sft_design.posttrain.audit_d640_bucket_gradients import gradient_metrics


class GradientMetricsTests(unittest.TestCase):
    def test_counts_are_chunk_independent_and_surface_new_nonzero_support(self):
        a = torch.tensor([[3., 0., -4.], [0., 0., 2.]])
        b = torch.tensor([[3., 1., -4.], [0., 0., 1.]])
        result = gradient_metrics(a, b, block=2)
        self.assertEqual(result, gradient_metrics(a, b))
        self.assertEqual(result["elements"], 6)
        self.assertEqual(result["different"], 2)
        self.assertEqual(result["changed_zero_support"], 1)
        self.assertEqual(result["max_abs_delta"], 1.)
        self.assertAlmostEqual(result["reference_l2"]**2, 29.)
        self.assertAlmostEqual(result["delta_l2"]**2, 2.)

    def test_rejects_nonfinite_and_shape_mismatch(self):
        with self.assertRaisesRegex(ValueError, "non-finite"):
            gradient_metrics(torch.tensor([0.]), torch.tensor([float("nan")]))
        with self.assertRaisesRegex(ValueError, "geometry"):
            gradient_metrics(torch.zeros(2), torch.zeros(3))
