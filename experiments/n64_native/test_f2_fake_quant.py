from __future__ import annotations

import math
import unittest

import mlx.core as mx

from f2_fake_quant import (
    fake_quantize_activation,
    fake_quantize_attention_score_q8_8,
    fake_quantize_attention_scores_q8_8_observed,
    fake_quantize_attention_value_mix_observed,
    fake_quantize_causal_attention_probabilities_q15,
    fake_quantize_kv_int8,
    fake_quantize_kv_int8_observed,
    fake_quantize_proposal_tanh_q14,
    fake_quantize_recurrent_update,
    fake_quantize_rmsnorm_q13,
    fake_quantize_residual_add,
    fake_quantize_sigmoid_q15,
    fake_quantize_softmax_exp_q15,
    fake_quantize_weight,
    fake_quantize_weight_tile,
)
from f2_numerics import (
    attention_score_q8_8_from_codes,
    quantize_q8_8_logit,
    proposal_tanh_q14_from_q8_8,
    quantize_q14_bounded,
    recurrent_update_float_contract,
    residual_add_activation_codes,
    rmsnorm_requantize_q13,
    sigmoid_q15_from_q8_8,
    softmax_exp_q15_from_q8_8,
)
from f2_quantization import (
    dequantize_activation_with_exponent,
    dequantize_kv_int8,
    quantize_activation_with_exponent,
    quantize_kv_int8,
    quantize_weight_signed,
)


class F2FakeQuantTests(unittest.TestCase):
    def test_activation_forward_matches_scalar_oracle(self):
        values = (-9000.0, -1.5, -0.5, 0.5, 1.5, 9000.0)
        x = mx.array(values, dtype=mx.float32)
        actual = fake_quantize_activation(x, 0)
        mx.eval(actual)
        expected = [
            dequantize_activation_with_exponent(
                quantize_activation_with_exponent(value, 0), 0
            )
            for value in values
        ]
        self.assertEqual(actual.tolist(), expected)

    def test_weight_forward_matches_scalar_oracle(self):
        values = (-3.0, -2.5, -1.5, -0.5, 0.5, 1.5, 3.0)
        x = mx.array(values, dtype=mx.float32)
        for bits in (2, 4):
            actual = fake_quantize_weight(x, 1.0, bits)
            mx.eval(actual)
            expected = [
                float(quantize_weight_signed(value, 1.0, bits))
                for value in values
            ]
            self.assertEqual(actual.tolist(), expected)

    def test_activation_ste_gradient_is_identity(self):
        def objective(x):
            return mx.sum(fake_quantize_activation(x, 0))

        x = mx.array([-2.0, 0.25, 3.0], dtype=mx.float32)
        grad = mx.grad(objective)(x)
        mx.eval(grad)
        self.assertEqual(grad.tolist(), [1.0, 1.0, 1.0])

    def test_weight_ste_gradient_is_identity(self):
        def objective(x):
            return mx.sum(fake_quantize_weight(x, 0.25, 2))

        x = mx.array([-1.0, 0.1, 1.0], dtype=mx.float32)
        grad = mx.grad(objective)(x)
        mx.eval(grad)
        self.assertEqual(grad.tolist(), [1.0, 1.0, 1.0])



    def test_kv_forward_matches_scalar_oracle(self):
        values = (-100.0, -0.25, 0.25, 1.0, 100.0)
        x = mx.array(values, dtype=mx.float32)
        actual = fake_quantize_kv_int8(x, 16384, 0)
        mx.eval(actual)
        expected = [
            dequantize_kv_int8(quantize_kv_int8(value, 16384, 0), 16384, 0)
            for value in values
        ]
        self.assertEqual(actual.tolist(), expected)

    def test_observed_attention_scores_match_explicit_metadata_oracle(self):
        query = mx.ones((1, 1, 1, 64), dtype=mx.float32)
        key = mx.full((1, 1, 1, 64), 0.5, dtype=mx.float32)
        actual = fake_quantize_attention_scores_q8_8_observed(query, key)

        query_scale = 2.0 ** math.ceil(math.log2(1.0 / 8191.0))
        query_exponent = int(round(math.log2(query_scale)))
        desired_key_scale = 0.5 / 127.0
        key_exponent = math.floor(math.log2(desired_key_scale)) + 1
        key_unit = math.ldexp(1.0, key_exponent) / 32768.0
        key_mantissa = min(
            32767,
            max(1, math.floor(desired_key_scale / key_unit + 0.5)),
        )
        expected = fake_quantize_attention_score_q8_8(
            query,
            key,
            query_exponent,
            key_mantissa,
            key_exponent,
        )
        mx.eval(actual, expected)
        self.assertEqual(
            float(actual[0, 0, 0, 0].item()),
            float(expected[0, 0, 0].item()),
        )

    def test_observed_attention_scores_support_gqa_and_backpropagate(self):
        query = mx.arange(2 * 2 * 64, dtype=mx.float32).reshape(1, 2, 2, 64) / 128.0
        key = mx.arange(2 * 64, dtype=mx.float32).reshape(1, 1, 2, 64) / 64.0
        actual = fake_quantize_attention_scores_q8_8_observed(query, key)
        mx.eval(actual)
        self.assertEqual(actual.shape, (1, 2, 2, 2))
        self.assertTrue(bool(mx.all(mx.isfinite(actual)).item()))

        def objective(value):
            return mx.sum(fake_quantize_attention_scores_q8_8_observed(value, key))

        grad = mx.grad(objective)(query)
        mx.eval(grad)
        self.assertTrue(bool(mx.all(mx.isfinite(grad)).item()))

    def test_observed_kv_uses_shared_head_exponent_and_per_position_scale(self):
        x = mx.array(
            [[[
                [0.25, -0.25],
                [1.0, -1.0],
            ]]],
            dtype=mx.float32,
        )
        actual = fake_quantize_kv_int8_observed(x)
        mx.eval(actual)
        self.assertEqual(actual.shape, x.shape)
        self.assertTrue(bool(mx.all(mx.isfinite(actual)).item()))
        self.assertLessEqual(float(mx.max(mx.abs(actual - x)).item()), 1.0 / 127.0)

    def test_observed_kv_ste_gradient_is_identity(self):
        x = mx.array([[[[0.2, -0.3], [0.7, -0.8]]]], dtype=mx.float32)

        def objective(value):
            return mx.sum(fake_quantize_kv_int8_observed(value))

        grad = mx.grad(objective)(x)
        mx.eval(grad)
        self.assertEqual(grad.tolist(), mx.ones_like(x).tolist())

    def test_kv_ste_gradient_is_identity(self):
        def objective(value):
            return mx.sum(fake_quantize_kv_int8(value, 16384, 0))

        grad = mx.grad(objective)(mx.array([-0.2, 0.3], dtype=mx.float32))
        mx.eval(grad)
        self.assertEqual(grad.tolist(), [1.0, 1.0])

    def test_sigmoid_lut_forward_matches_integer_oracle(self):
        values = (-9.0, -1.5, 0.0, 1.5, 9.0)
        logits = mx.array(values, dtype=mx.float32)
        actual = fake_quantize_sigmoid_q15(logits)
        mx.eval(actual)
        expected = [
            sigmoid_q15_from_q8_8(quantize_q8_8_logit(value)) / 32767.0
            for value in values
        ]
        for got, want in zip(actual.tolist(), expected, strict=True):
            self.assertAlmostEqual(got, want, places=7)

    def test_sigmoid_lut_ste_uses_smooth_sigmoid_gradient(self):
        def objective(value):
            return mx.sum(fake_quantize_sigmoid_q15(value))

        grad = mx.grad(objective)(mx.array([0.0], dtype=mx.float32))
        mx.eval(grad)
        self.assertAlmostEqual(grad.item(), 0.25, places=7)





    def test_attention_score_forward_matches_integer_oracle(self):
        query = mx.array([[0.25] * 64], dtype=mx.float32)
        key = mx.array([[0.5] * 64], dtype=mx.float32)
        actual = fake_quantize_attention_score_q8_8(
            query, key, query_exponent=-8, key_mantissa=16384, key_exponent=0
        )
        mx.eval(actual)
        query_codes = (64,) * 64
        key_codes = (1,) * 64
        expected_code = attention_score_q8_8_from_codes(
            query_codes, key_codes, -8, 16384, 0
        )
        self.assertEqual(actual.tolist(), [expected_code / 256.0])

    def test_attention_score_ste_uses_smooth_dot_gradient(self):
        key = mx.array([[0.5] * 64], dtype=mx.float32)

        def objective(query):
            return mx.sum(
                fake_quantize_attention_score_q8_8(
                    query, key, query_exponent=-8, key_mantissa=16384, key_exponent=0
                )
            )

        query = mx.zeros((1, 64), dtype=mx.float32)
        grad = mx.grad(objective)(query)
        mx.eval(grad)
        self.assertEqual(grad.tolist(), [[0.0625] * 64])

    def test_causal_attention_probability_mass_is_exact_q15(self):
        scores = mx.zeros((1, 1, 2, 2), dtype=mx.float32)
        actual = fake_quantize_causal_attention_probabilities_q15(scores)
        mx.eval(actual)
        self.assertEqual(actual.shape, scores.shape)
        self.assertEqual(actual[0, 0, 0].tolist(), [1.0, 0.0])
        expected = [16384 / 32767.0, 16383 / 32767.0]
        for got, want in zip(actual[0, 0, 1].tolist(), expected, strict=True):
            self.assertAlmostEqual(got, want, places=7)

        codes = mx.floor(actual * 32767.0 + 0.5).astype(mx.int32)
        mx.eval(codes)
        self.assertEqual(mx.sum(codes, axis=-1).tolist(), [[[32767, 32767]]])

    def test_observed_attention_value_mix_matches_worked_target_scale(self):
        probabilities = mx.array(
            [[[[16384 / 32767.0, 16383 / 32767.0]]]], dtype=mx.float32
        )
        values = mx.array([[[[1.0], [-0.5]]]], dtype=mx.float32)
        actual = fake_quantize_attention_value_mix_observed(probabilities, values)
        mx.eval(actual)
        self.assertEqual(actual.shape, (1, 1, 1, 1))
        self.assertAlmostEqual(actual.item(), 0.25, places=4)

        def objective(value):
            return mx.sum(fake_quantize_attention_value_mix_observed(probabilities, value))

        grad = mx.grad(objective)(values)
        mx.eval(grad)
        self.assertTrue(bool(mx.all(mx.isfinite(grad)).item()))

    def test_softmax_exp_lut_forward_matches_integer_oracle(self):
        values = (-17.0, -1.0, 0.0, 1.0)
        deltas = mx.array(values, dtype=mx.float32)
        actual = fake_quantize_softmax_exp_q15(deltas)
        mx.eval(actual)
        expected = [
            softmax_exp_q15_from_q8_8(
                min(0, max(-(16 << 8), int(math.floor(value * 256.0 + 0.5))))
            ) / 32767.0
            for value in values
        ]
        for got, want in zip(actual.tolist(), expected, strict=True):
            self.assertAlmostEqual(got, want, places=7)

    def test_softmax_exp_lut_ste_uses_smooth_exp_gradient(self):
        def objective(value):
            return mx.sum(fake_quantize_softmax_exp_q15(value))

        grad = mx.grad(objective)(mx.array([-1.0], dtype=mx.float32))
        mx.eval(grad)
        self.assertAlmostEqual(grad.item(), math.exp(-1.0), places=7)




    def test_rmsnorm_forward_matches_integer_oracle(self):
        values = (1.0, -1.0)
        x = mx.array([values], dtype=mx.float32)
        actual = fake_quantize_rmsnorm_q13(
            x, (8192, 8192), output_exponent=-12
        )
        mx.eval(actual)
        expected_codes = rmsnorm_requantize_q13(
            values, (8192, 8192), output_exponent=-12
        )
        expected = [[code / 4096.0 for code in expected_codes]]
        self.assertEqual(actual.tolist(), expected)

    def test_rmsnorm_gradient_is_finite(self):
        def objective(value):
            return mx.sum(
                fake_quantize_rmsnorm_q13(
                    value, (8192, 8192), output_exponent=-12
                )
            )

        grad = mx.grad(objective)(mx.array([[1.0, -0.5]], dtype=mx.float32))
        mx.eval(grad)
        self.assertTrue(bool(mx.all(mx.isfinite(grad)).item()))

    def test_residual_add_forward_matches_integer_reference(self):
        left = mx.array([1.0, -1.0, 0.5], dtype=mx.float32)
        right = mx.array([1.0, -1.0, 0.25], dtype=mx.float32)
        actual = fake_quantize_residual_add(left, right, -10, -9, -10)
        mx.eval(actual)
        left_codes = [1024, -1024, 512]
        right_codes = [512, -512, 128]
        expected_codes = [
            residual_add_activation_codes(a, -10, b, -9, -10)
            for a, b in zip(left_codes, right_codes, strict=True)
        ]
        expected = [code / 1024.0 for code in expected_codes]
        self.assertEqual(actual.tolist(), expected)

    def test_residual_add_gradient_is_plain_add(self):
        right = mx.array([0.25, -0.5], dtype=mx.float32)

        def objective(left):
            return mx.sum(fake_quantize_residual_add(left, right, -10, -10, -10))

        grad = mx.grad(objective)(mx.array([0.1, 0.2], dtype=mx.float32))
        mx.eval(grad)
        self.assertEqual(grad.tolist(), [1.0, 1.0])



    def test_proposal_tanh_forward_matches_integer_oracle(self):
        values = (-5.0, -1.0, 0.0, 1.0, 5.0)
        logits = mx.array(values, dtype=mx.float32)
        actual = fake_quantize_proposal_tanh_q14(logits)
        mx.eval(actual)
        expected = [
            proposal_tanh_q14_from_q8_8(
                min(4 << 8, max(-(4 << 8), int(math.floor(value * 256.0 + 0.5))))
            ) / 16384.0
            for value in values
        ]
        for got, want in zip(actual.tolist(), expected, strict=True):
            self.assertAlmostEqual(got, want, places=7)

    def test_proposal_tanh_ste_uses_smooth_tanh_gradient(self):
        def objective(value):
            return mx.sum(fake_quantize_proposal_tanh_q14(value))

        grad = mx.grad(objective)(mx.array([0.0], dtype=mx.float32))
        mx.eval(grad)
        self.assertAlmostEqual(grad.item(), 1.0, places=7)

    def test_recurrent_update_forward_matches_integer_oracle(self):
        states = (0.5, -0.25, 0.0)
        proposals = (-0.25, 0.5, 0.125)
        logits = (0.0, -1.0, 1.0)
        actual = fake_quantize_recurrent_update(
            mx.array(states, dtype=mx.float32),
            mx.array(proposals, dtype=mx.float32),
            mx.array(logits, dtype=mx.float32),
        )
        mx.eval(actual)
        expected = [
            recurrent_update_float_contract(state, proposal, logit)
            for state, proposal, logit in zip(states, proposals, logits, strict=True)
        ]
        self.assertEqual(actual.tolist(), expected)

    def test_recurrent_update_uses_smooth_state_gradient(self):
        proposal = mx.array([-0.25], dtype=mx.float32)
        logit = mx.array([0.0], dtype=mx.float32)

        def objective(state):
            return mx.sum(fake_quantize_recurrent_update(state, proposal, logit))

        grad = mx.grad(objective)(mx.array([0.5], dtype=mx.float32))
        mx.eval(grad)
        self.assertAlmostEqual(grad.item(), 0.5, places=7)

    def test_target_tile_forward_uses_q15_row_scales(self):
        weights = mx.array([[0.25, -0.25]] * 8, dtype=mx.float32)
        mantissas = (16384,) * 8
        actual = fake_quantize_weight_tile(weights, mantissas, 0, 4)
        mx.eval(actual)
        self.assertEqual(actual.tolist(), [[0.5, 0.0]] * 8)

    def test_target_tile_ste_gradient_is_identity(self):
        weights = mx.zeros((8, 2), dtype=mx.float32)
        mantissas = (16384,) * 8

        def objective(value):
            return mx.sum(fake_quantize_weight_tile(value, mantissas, 0, 2))

        grad = mx.grad(objective)(weights)
        mx.eval(grad)
        self.assertEqual(grad.tolist(), [[1.0, 1.0]] * 8)

    def test_target_tile_metadata_fails_closed(self):
        weights = mx.zeros((8, 2), dtype=mx.float32)
        with self.assertRaisesRegex(ValueError, "eight row-scale"):
            fake_quantize_weight_tile(weights, (16384,) * 7, 0, 4)
        with self.assertRaisesRegex(ValueError, "exactly eight output"):
            fake_quantize_weight_tile(mx.zeros((7, 2)), (16384,) * 8, 0, 4)

    def test_invalid_scale_and_precision_fail_closed(self):
        x = mx.array([0.0])
        with self.assertRaisesRegex(ValueError, "positive"):
            fake_quantize_weight(x, 0.0, 4)
        with self.assertRaisesRegex(ValueError, "INT2 or INT4"):
            fake_quantize_weight(x, 1.0, 3)


if __name__ == "__main__":
    unittest.main()
