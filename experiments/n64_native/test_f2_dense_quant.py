from __future__ import annotations

import unittest

import mlx.core as mx

from f2_dense_quant import (
    fake_quantize_activation_observed,
    fake_quantize_int16_channels_observed,
    fake_quantize_residual_add_observed,
    fake_quantize_rmsnorm_observed,
    fake_quantize_silu_observed,
    fake_quantized_linear_observed,
    fake_quantize_weight_matrix_observed,
)
from f2_tile_quantization import fake_quantize_tile_from_scales


class F2DenseQuantTests(unittest.TestCase):


    def test_activation_observer_chooses_smallest_fitting_power_of_two(self):
        x = mx.array([[8191.0, -8191.0], [8192.0, -8192.0]], dtype=mx.float32)
        actual = fake_quantize_activation_observed(x)
        mx.eval(actual)
        self.assertEqual(
            actual.tolist(),
            [[8191.0, -8191.0], [8192.0, -8192.0]],
        )

    def test_activation_observer_ste_gradient_is_identity(self):
        def objective(value):
            return mx.sum(fake_quantize_activation_observed(value))

        grad = mx.grad(objective)(mx.array([[0.25, -0.25]], dtype=mx.float32))
        mx.eval(grad)
        self.assertEqual(grad.tolist(), [[1.0, 1.0]])









    def test_int16_channel_observer_uses_independent_power_of_two_scales(self):
        values = mx.array(
            [
                [1.0, -1.0],
                [0.25, -0.25],
            ],
            dtype=mx.float32,
        )
        actual = fake_quantize_int16_channels_observed(values)
        mx.eval(actual)
        self.assertEqual(actual.shape, values.shape)
        for got_row, want_row in zip(actual.tolist(), values.tolist(), strict=True):
            for got, want in zip(got_row, want_row, strict=True):
                self.assertAlmostEqual(got, want, places=6)

    def test_int16_channel_observer_backpropagates(self):
        def objective(value):
            return mx.sum(fake_quantize_int16_channels_observed(value))

        grad = mx.grad(objective)(mx.ones((2, 4), dtype=mx.float32))
        mx.eval(grad)
        self.assertEqual(grad.tolist(), [[1.0] * 4, [1.0] * 4])

    def test_observed_residual_matches_explicit_power_of_two_alignment(self):
        left = mx.array([[1.0, -1.0, 0.5]], dtype=mx.float32)
        right = mx.array([[1.0, -1.0, 0.25]], dtype=mx.float32)
        actual = fake_quantize_residual_add_observed(left, right)
        mx.eval(actual)
        self.assertEqual(actual.tolist(), [[2.0, -2.0, 0.75]])

    def test_observed_residual_uses_plain_add_gradient(self):
        right = mx.array([[0.25, -0.5]], dtype=mx.float32)

        def objective(left):
            return mx.sum(fake_quantize_residual_add_observed(left, right))

        grad = mx.grad(objective)(mx.array([[0.1, 0.2]], dtype=mx.float32))
        mx.eval(grad)
        self.assertEqual(grad.tolist(), [[1.0, 1.0]])

    def test_observed_rmsnorm_matches_explicit_contract_fixture(self):
        x = mx.array([[1.0, -1.0]], dtype=mx.float32)
        gamma = mx.array([1.0, 1.0], dtype=mx.float32)
        actual = fake_quantize_rmsnorm_observed(x, gamma)
        mx.eval(actual)
        self.assertEqual(actual.tolist(), [[1.0, -1.0]])

    def test_observed_rmsnorm_quantizes_gamma_q13(self):
        x = mx.array([[1.0, -1.0]], dtype=mx.float32)
        gamma = mx.array([1.0 + 1.0 / 16384.0, 1.0], dtype=mx.float32)
        actual = fake_quantize_rmsnorm_observed(x, gamma)
        baseline = fake_quantize_rmsnorm_observed(
            x, mx.array([1.0, 1.0], dtype=mx.float32)
        )
        mx.eval(actual, baseline)
        self.assertEqual(actual.tolist(), baseline.tolist())

    def test_observed_rmsnorm_backpropagates(self):
        gamma = mx.array([1.0, 1.0], dtype=mx.float32)

        def objective(x):
            return mx.sum(fake_quantize_rmsnorm_observed(x, gamma))

        grad = mx.grad(objective)(mx.array([[1.0, -0.5]], dtype=mx.float32))
        mx.eval(grad)
        self.assertTrue(bool(mx.all(mx.isfinite(grad)).item()))

    def test_biasless_linear_identity_fixture(self):
        x = mx.array([[1.0] + [0.0] * 7], dtype=mx.float32)
        weight = mx.eye(8, dtype=mx.float32)
        actual = fake_quantized_linear_observed(x, weight, 4)
        mx.eval(actual)
        self.assertEqual(actual.tolist(), x.tolist())

    def test_silu_observer_matches_scalar_integer_contract(self):
        x = mx.array([[1.0, -1.0, 0.0]], dtype=mx.float32)
        actual = fake_quantize_silu_observed(x)
        mx.eval(actual)
        self.assertEqual(actual.tolist(), [[2994 / 4096.0, -1101 / 4096.0, 0.0]])

    def test_silu_observer_uses_smooth_gradient(self):
        def objective(value):
            return mx.sum(fake_quantize_silu_observed(value))

        x = mx.array([[0.25, -0.25]], dtype=mx.float32)
        grad = mx.grad(objective)(x)
        mx.eval(grad)
        expected = mx.grad(lambda value: mx.sum(value * mx.sigmoid(value)))(x)
        mx.eval(expected)
        self.assertTrue(bool(mx.all(mx.abs(grad - expected) < 1.0e-6).item()))

    def test_biasless_linear_can_leave_final_output_unrequantized(self):
        x = mx.array([[0.6] + [0.0] * 7], dtype=mx.float32)
        weight = mx.eye(8, dtype=mx.float32)
        actual = fake_quantized_linear_observed(
            x, weight, 4, requantize_output=False
        )
        mx.eval(actual)
        self.assertEqual(actual.shape, (1, 8))

    def test_biasless_linear_backpropagates(self):
        weight = mx.eye(8, dtype=mx.float32)

        def objective(x):
            return mx.sum(fake_quantized_linear_observed(x, weight, 4))

        grad = mx.grad(objective)(mx.ones((1, 8), dtype=mx.float32))
        mx.eval(grad)
        self.assertTrue(bool(mx.all(mx.isfinite(grad)).item()))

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
