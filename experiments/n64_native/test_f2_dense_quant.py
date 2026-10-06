from __future__ import annotations

import unittest

import mlx.core as mx

from f2_dense_quant import fake_quantize_weight_matrix_observed
from f2_tile_quantization import fake_quantize_tile_from_scales


class F2DenseQuantTests(unittest.TestCase):
    def test_observer_matches_exact_tile_metadata_for_known_scales(self):
        # INT4 rows span [-3.5, +3.0]. With code bounds [-8,+7], the
        # minimum non-saturating scale is max(3.5/8, 3.0/7) = 0.4375.
        weights = mx.array(
            [[-3.5, -2.0, 0.0, 3.0]] * 8,
            dtype=mx.float32,
        )
        actual = fake_quantize_weight_matrix_observed(weights, 4)
        expected, _, _ = fake_quantize_tile_from_scales(
            weights,
            (0.4375,) * 8,
            4,
        )
        mx.eval(actual, expected)
        self.assertEqual(actual.tolist(), expected.tolist())

    def test_int2_observer_respects_asymmetric_codebook(self):
        weights = mx.array([[-2.0, 1.0]] * 8, dtype=mx.float32)
        actual = fake_quantize_weight_matrix_observed(weights, 2)
        mx.eval(actual)
        self.assertEqual(actual.tolist(), [[-2.0, 1.0]] * 8)

    def test_observed_matrix_ste_gradient_is_identity(self):
        weights = mx.array([[-2.0, 1.0]] * 8, dtype=mx.float32)

        def objective(value):
            return mx.sum(fake_quantize_weight_matrix_observed(value, 2))

        grad = mx.grad(objective)(weights)
        mx.eval(grad)
        self.assertEqual(grad.tolist(), [[1.0, 1.0]] * 8)

    def test_rows_must_form_target_tiles(self):
        with self.assertRaisesRegex(ValueError, "multiple of eight"):
            fake_quantize_weight_matrix_observed(mx.zeros((7, 8)), 4)


if __name__ == "__main__":
    unittest.main()
