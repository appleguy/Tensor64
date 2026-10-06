from __future__ import annotations

import unittest

from f2_numerics import (
    INT16_MAX,
    INT16_MIN,
    accumulate_attention_values_q15,
    attention_score_q8_8_from_codes,
    align_power_of_two_code,
    dequantize_q14,
    normalize_q15_probability_mass,
    proposal_tanh_q14_from_q8_8,
    proposal_tanh_q14_table,
    quantize_q14_bounded,
    quantize_q8_8_logit,
    recurrent_update_float_contract,
    recurrent_update_q14_q15,
    residual_add_activation_codes,
    rmsnorm_requantize_q13,
    round_div_ties_positive,
    saturate_int16,
    sigmoid_q15_from_q8_8,
    silu_activation_code,
    sigmoid_q15_table,
    softmax_exp_q15_from_q8_8,
    softmax_exp_q15_table,
    stage_int8_value_with_q15_mantissa,
)


class F2NumericsTests(unittest.TestCase):
    def test_round_ties_toward_positive_infinity(self):
        self.assertEqual(round_div_ties_positive(1, 2), 1)
        self.assertEqual(round_div_ties_positive(-1, 2), 0)
        self.assertEqual(round_div_ties_positive(3, 2), 2)
        self.assertEqual(round_div_ties_positive(-3, 2), -1)

    def test_saturate_int16(self):
        self.assertEqual(saturate_int16(INT16_MAX + 1), INT16_MAX)
        self.assertEqual(saturate_int16(INT16_MIN - 1), INT16_MIN)

    def test_recurrent_worked_example(self):
        self.assertEqual(
            recurrent_update_q14_q15(
                state=8192,
                candidate=-4096,
                gate=8192,
            ),
            5120,
        )


    def test_sigmoid_lut_contract(self):
        table = sigmoid_q15_table()
        self.assertEqual(len(table), 4097)
        self.assertEqual(sigmoid_q15_from_q8_8(0), 16384)
        self.assertEqual(sigmoid_q15_from_q8_8(-(9 << 8)), table[0])
        self.assertEqual(sigmoid_q15_from_q8_8(9 << 8), table[-1])
        self.assertTrue(all(a <= b for a, b in zip(table, table[1:])))


    def test_q15_probability_mass_worked_example(self):
        self.assertEqual(
            normalize_q15_probability_mass((32767, 32767)),
            (16384, 16383),
        )

    def test_q15_probability_mass_is_exact_and_fixed_tie_order(self):
        probs = normalize_q15_probability_mass((1, 1, 1))
        self.assertEqual(sum(probs), 32767)
        self.assertEqual(probs, (10923, 10922, 10922))


    def test_recurrent_float_contract_quantizes_every_input(self):
        self.assertEqual(quantize_q14_bounded(1.0), 16383)
        self.assertEqual(quantize_q14_bounded(-1.0), -16383)
        self.assertEqual(dequantize_q14(8192), 0.5)
        self.assertEqual(quantize_q8_8_logit(9.0), 2048)
        self.assertEqual(quantize_q8_8_logit(-9.0), -2048)
        result = recurrent_update_float_contract(0.5, -0.25, 0.0)
        self.assertAlmostEqual(result, 0.125)





    def test_proposal_tanh_is_derived_from_doubled_sigmoid(self):
        table = proposal_tanh_q14_table()
        self.assertEqual(len(table), 2049)
        self.assertEqual(proposal_tanh_q14_from_q8_8(0), 0)
        self.assertEqual(
            proposal_tanh_q14_from_q8_8(256),
            sigmoid_q15_from_q8_8(512) - 16384,
        )
        self.assertEqual(proposal_tanh_q14_from_q8_8(5 << 8), table[-1])
        self.assertEqual(proposal_tanh_q14_from_q8_8(-(5 << 8)), table[0])
        self.assertTrue(all(a <= b for a, b in zip(table, table[1:])))



    def test_rmsnorm_requantize_q13_symmetric_unit_vector(self):
        self.assertEqual(
            rmsnorm_requantize_q13(
                (1.0, -1.0),
                (8192, 8192),
                output_exponent=-12,
            ),
            (4096, -4096),
        )

    def test_rmsnorm_requantize_q13_zero_and_saturation(self):
        self.assertEqual(
            rmsnorm_requantize_q13((0.0, 0.0), (8192, 8192), -12),
            (0, 0),
        )
        self.assertEqual(
            rmsnorm_requantize_q13((1.0,), (32767,), -16),
            (8191,),
        )

    def test_rmsnorm_requantize_q13_rejects_bad_gamma(self):
        with self.assertRaisesRegex(ValueError, "signed int16"):
            rmsnorm_requantize_q13((1.0,), (32768,), -12)

    def test_attention_score_q8_8_from_supplied_scales(self):
        query = (256,) * 64
        key = (1,) * 64
        self.assertEqual(
            attention_score_q8_8_from_codes(query, key, -8, 16384, 0),
            1024,
        )

    def test_attention_score_rejects_wrong_head_geometry(self):
        with self.assertRaisesRegex(ValueError, "exactly 64"):
            attention_score_q8_8_from_codes((0,) * 63, (0,) * 63, 0, 16384, 0)

    def test_softmax_exp_lut_contract(self):
        table = softmax_exp_q15_table()
        self.assertEqual(len(table), 4097)
        self.assertEqual(softmax_exp_q15_from_q8_8(0), 32767)
        self.assertEqual(softmax_exp_q15_from_q8_8(1 << 8), 32767)
        self.assertEqual(softmax_exp_q15_from_q8_8(-(17 << 8)), table[0])
        self.assertTrue(all(a <= b for a, b in zip(table, table[1:])))

    def test_softmax_equal_scores_match_probability_worked_example(self):
        weights = (
            softmax_exp_q15_from_q8_8(0),
            softmax_exp_q15_from_q8_8(0),
        )
        self.assertEqual(normalize_q15_probability_mass(weights), (16384, 16383))

    def test_silu_activation_code_uses_q15_gate_and_ties_positive_shift(self):
        self.assertEqual(silu_activation_code(1024, -10), 749)
        self.assertEqual(silu_activation_code(-1024, -10), -275)
        self.assertEqual(silu_activation_code(0, -10), 0)

    def test_attention_value_accumulation_worked_example(self):
        self.assertEqual(
            accumulate_attention_values_q15((16384, 16383), (8192, -4096)),
            2048,
        )

    def test_int8_value_staging_rounds_ties_positive(self):
        self.assertEqual(stage_int8_value_with_q15_mantissa(1, 128), 1)
        self.assertEqual(stage_int8_value_with_q15_mantissa(-1, 128), 0)


    def test_power_of_two_alignment_uses_ties_positive(self):
        self.assertEqual(align_power_of_two_code(1, -1, 0), 1)
        self.assertEqual(align_power_of_two_code(-1, -1, 0), 0)
        self.assertEqual(align_power_of_two_code(3, 1, 0), 6)

    def test_residual_alignment_accumulates_before_single_clamp(self):
        self.assertEqual(residual_add_activation_codes(4096, 0, 2048, 1, 0), 8191)
        self.assertEqual(residual_add_activation_codes(-4096, 0, -2048, 1, 0), -8191)
        self.assertEqual(residual_add_activation_codes(1024, 0, 1024, -1, 0), 1536)

    def test_recurrent_gate_bounds(self):
        with self.assertRaisesRegex(ValueError, "gate"):
            recurrent_update_q14_q15(0, 0, -1)
        with self.assertRaisesRegex(ValueError, "gate"):
            recurrent_update_q14_q15(0, 0, 32768)


if __name__ == "__main__":
    unittest.main()
