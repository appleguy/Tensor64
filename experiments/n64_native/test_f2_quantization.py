from __future__ import annotations

import unittest

from f2_quantization import (
    ACTIVATION_CODE_MAX,
    dequantize_activation_with_exponent,
    dequantize_kv_int8,
    offset_binary_dot,
    offset_binary_to_signed_weight,
    quantize_activation_with_exponent,
    quantize_kv_int8,
    quantize_ratio_rational,
    quantize_weight_signed,
    row_scale_from_q15,
    signed_weight_to_offset_binary,
)


class F2QuantizationTests(unittest.TestCase):
    def test_activation_rounding_ties_toward_positive_infinity(self):
        self.assertEqual(quantize_activation_with_exponent(0.5, 0), 1)
        self.assertEqual(quantize_activation_with_exponent(-0.5, 0), 0)
        self.assertEqual(quantize_activation_with_exponent(1.5, 0), 2)
        self.assertEqual(quantize_activation_with_exponent(-1.5, 0), -1)

    def test_activation_saturates_to_dense_projection_contract(self):
        self.assertEqual(
            quantize_activation_with_exponent(1e9, 0), ACTIVATION_CODE_MAX
        )
        self.assertEqual(
            quantize_activation_with_exponent(-1e9, 0), -ACTIVATION_CODE_MAX
        )
        code = quantize_activation_with_exponent(0.75, -10)
        self.assertEqual(code, 768)
        self.assertEqual(dequantize_activation_with_exponent(code, -10), 0.75)

    def test_int4_offset_binary_codebook(self):
        self.assertEqual(signed_weight_to_offset_binary(-8, 4), 0)
        self.assertEqual(signed_weight_to_offset_binary(0, 4), 8)
        self.assertEqual(signed_weight_to_offset_binary(7, 4), 15)
        self.assertEqual(
            [offset_binary_to_signed_weight(code, 4) for code in range(16)],
            list(range(-8, 8)),
        )

    def test_int2_offset_binary_codebook_has_exact_zero(self):
        self.assertEqual(
            [offset_binary_to_signed_weight(code, 2) for code in range(4)],
            [-2, -1, 0, 1],
        )
        self.assertEqual(signed_weight_to_offset_binary(0, 2), 2)

    def test_offset_binary_dot_matches_design_study_example(self):
        activations = (1024, -512, 256, 512)
        self.assertEqual(offset_binary_dot((0, 3, 2, 1), activations, 2), -3072)
        self.assertEqual(offset_binary_dot((6, 9, 8, 7), activations, 4), -3072)

    def test_weight_quantization_uses_asymmetric_integer_ranges(self):
        self.assertEqual(quantize_weight_signed(-2.5, 1.0, 2), -2)
        self.assertEqual(quantize_weight_signed(-1.5, 1.0, 2), -1)
        self.assertEqual(quantize_weight_signed(0.5, 1.0, 2), 1)
        self.assertEqual(quantize_weight_signed(8.0, 1.0, 4), 7)
        self.assertEqual(quantize_weight_signed(-9.0, 1.0, 4), -8)


    def test_kv_int8_uses_supplied_q15_scale_metadata(self):
        self.assertEqual(quantize_kv_int8(0.25, 16384, 0), 1)
        self.assertEqual(quantize_kv_int8(-0.25, 16384, 0), 0)
        self.assertEqual(dequantize_kv_int8(2, 16384, 0), 1.0)

    def test_kv_int8_saturates_to_symmetric_127_range(self):
        self.assertEqual(quantize_kv_int8(1e9, 16384, 0), 127)
        self.assertEqual(quantize_kv_int8(-1e9, 16384, 0), -127)

    def test_row_scale_metadata_contract(self):
        self.assertEqual(row_scale_from_q15(16384, 0), 0.5)
        self.assertEqual(row_scale_from_q15(16384, 2), 2.0)

    def test_integer_oracle_matches_ties_positive(self):
        self.assertEqual(quantize_ratio_rational(1, 2, -8, 7), 1)
        self.assertEqual(quantize_ratio_rational(-1, 2, -8, 7), 0)
        self.assertEqual(quantize_ratio_rational(100, 1, -8, 7), 7)


if __name__ == "__main__":
    unittest.main()
