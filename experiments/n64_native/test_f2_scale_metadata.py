from __future__ import annotations

import unittest

from f2_scale_metadata import decode_row_scale_tile, encode_row_scale_tile


class F2ScaleMetadataTests(unittest.TestCase):
    def test_half_scale_normalizes_to_q15_half_at_exponent_zero(self):
        mantissas, exponent = encode_row_scale_tile((0.5,) * 8)
        self.assertEqual(exponent, 0)
        self.assertEqual(mantissas, (16384,) * 8)
        self.assertEqual(decode_row_scale_tile(mantissas, exponent), (0.5,) * 8)

    def test_exact_power_of_two_uses_next_exponent(self):
        mantissas, exponent = encode_row_scale_tile((1.0,) * 8)
        self.assertEqual(exponent, 1)
        self.assertEqual(mantissas, (16384,) * 8)

    def test_rows_share_exponent_without_forcing_each_row_normalized(self):
        scales = (0.75, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125)
        mantissas, exponent = encode_row_scale_tile(scales)
        self.assertEqual(exponent, 0)
        self.assertEqual(mantissas[0], 24576)
        self.assertEqual(mantissas[1], 16384)
        self.assertLess(mantissas[-1], 16384)
        decoded = decode_row_scale_tile(mantissas, exponent)
        self.assertEqual(decoded, scales)

    def test_tiny_row_scale_clamps_to_minimum_legal_mantissa(self):
        scales = (1.0, 1e-30, 1e-30, 1e-30, 1e-30, 1e-30, 1e-30, 1e-30)
        mantissas, exponent = encode_row_scale_tile(scales)
        self.assertEqual(exponent, 1)
        self.assertEqual(mantissas[0], 16384)
        self.assertEqual(mantissas[1:], (1,) * 7)

    def test_invalid_tile_fails_closed(self):
        with self.assertRaisesRegex(ValueError, "exactly eight"):
            encode_row_scale_tile((1.0,) * 7)
        with self.assertRaisesRegex(ValueError, "positive"):
            encode_row_scale_tile((1.0,) * 7 + (0.0,))


if __name__ == "__main__":
    unittest.main()
