from __future__ import annotations

import unittest

import mlx.core as mx

from f2_embedding import fake_quantize_embedding_lookup_observed


class F2EmbeddingTests(unittest.TestCase):
    def test_lookup_quantizes_rows_independently(self):
        weight = mx.array(
            [
                [-3.5, 0.0, 3.0, 0.0],
                [-1.0, 0.0, 0.875, 0.0],
            ],
            dtype=mx.float32,
        )
        actual = fake_quantize_embedding_lookup_observed(
            weight,
            mx.array([[0, 1]], dtype=mx.int32),
        )
        mx.eval(actual)
        self.assertEqual(actual.shape, (1, 2, 4))
        self.assertEqual(actual.tolist()[0][0], [-3.5, 0.0, 3.0625, 0.0])
        self.assertEqual(actual.tolist()[0][1], [-1.0, 0.0, 0.875, 0.0])

    def test_lookup_does_not_require_eight_rows(self):
        weight = mx.eye(3, dtype=mx.float32)
        actual = fake_quantize_embedding_lookup_observed(
            weight,
            mx.array([2], dtype=mx.int32),
        )
        mx.eval(actual)
        self.assertEqual(actual.shape, (1, 3))

    def test_lookup_gradient_flows_to_selected_weight_rows(self):
        token_ids = mx.array([1], dtype=mx.int32)

        def objective(weight):
            return mx.sum(fake_quantize_embedding_lookup_observed(weight, token_ids))

        weight = mx.zeros((3, 4), dtype=mx.float32)
        grad = mx.grad(objective)(weight)
        mx.eval(grad)
        self.assertEqual(grad.tolist()[0], [0.0] * 4)
        self.assertEqual(grad.tolist()[1], [1.0] * 4)
        self.assertEqual(grad.tolist()[2], [0.0] * 4)


if __name__ == "__main__":
    unittest.main()
