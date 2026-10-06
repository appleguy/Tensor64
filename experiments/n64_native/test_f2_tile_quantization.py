from __future__ import annotations

import unittest

import mlx.core as mx

from f2_tile_quantization import fake_quantize_tile_from_scales


class F2TileQuantizationTests(unittest.TestCase):
    def test_scale_encoding_and_forward_share_exact_metadata(self):
        weights = mx.array([[0.25, -0.25]] * 8, dtype=mx.float32)
        quantized, mantissas, exponent = fake_quantize_tile_from_scales(
            weights,
            (0.5,) * 8,
            4,
        )
        mx.eval(quantized)
        self.assertEqual(mantissas, (16384,) * 8)
        self.assertEqual(exponent, 0)
        self.assertEqual(quantized.tolist(), [[0.5, 0.0]] * 8)

    def test_per_row_scales_survive_shared_exponent_encoding(self):
        weights = mx.array([[1.0]] * 8, dtype=mx.float32)
        scales = (0.75, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125)
        quantized, mantissas, exponent = fake_quantize_tile_from_scales(
            weights, scales, 4
        )
        mx.eval(quantized)
        self.assertEqual(exponent, 0)
        self.assertEqual(mantissas[:3], (24576, 16384, 8192))
        self.assertEqual(quantized.shape, (8, 1))

    def test_gradient_remains_straight_through(self):
        scales = (0.5,) * 8

        def objective(weights):
            quantized, _, _ = fake_quantize_tile_from_scales(weights, scales, 2)
            return mx.sum(quantized)

        weights = mx.zeros((8, 2), dtype=mx.float32)
        grad = mx.grad(objective)(weights)
        mx.eval(grad)
        self.assertEqual(grad.tolist(), [[1.0, 1.0]] * 8)


if __name__ == "__main__":
    unittest.main()
