from __future__ import annotations

import unittest

import mlx.core as mx

from f2_output_head import (
    fake_quantize_output_head,
    fake_quantize_output_head_observed,
)


class F2OutputHeadTests(unittest.TestCase):
    def test_identity_fixture_preserves_two_stage_result(self):
        x = mx.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
        identity = mx.eye(8, dtype=mx.float32)
        logits = fake_quantize_output_head(
            x,
            identity,
            identity,
            (1.0,) * 8,
            (1.0,) * 8,
            intermediate_exponent=0,
        )
        mx.eval(logits)
        self.assertEqual(logits.tolist(), x.tolist())



    def test_observed_head_matches_explicit_target_contract(self):
        x = mx.array([[1.0] + [0.0] * 7], dtype=mx.float32)
        identity = mx.eye(8, dtype=mx.float32)
        desired_row_scale = 1.0 / 7.0
        explicit = fake_quantize_output_head(
            x,
            identity,
            identity,
            (desired_row_scale,) * 8,
            (desired_row_scale,) * 8,
            intermediate_exponent=-12,
        )
        observed = fake_quantize_output_head_observed(x, identity, identity)
        mx.eval(explicit, observed)
        self.assertEqual(observed.tolist(), explicit.tolist())

    def test_bottleneck_requantization_is_explicit(self):
        x = mx.array([[0.6] + [0.0] * 7], dtype=mx.float32)
        identity = mx.eye(8, dtype=mx.float32)
        logits = fake_quantize_output_head(
            x,
            identity,
            identity,
            (1.0,) * 8,
            (1.0,) * 8,
            intermediate_exponent=0,
        )
        mx.eval(logits)
        self.assertEqual(logits.tolist()[0][0], 1.0)

    def test_head_path_backpropagates(self):
        identity = mx.eye(8, dtype=mx.float32)

        def objective(x):
            return mx.sum(
                fake_quantize_output_head(
                    x,
                    identity,
                    identity,
                    (1.0,) * 8,
                    (1.0,) * 8,
                    intermediate_exponent=0,
                )
            )

        grad = mx.grad(objective)(mx.ones((1, 8), dtype=mx.float32))
        mx.eval(grad)
        self.assertTrue(bool(mx.all(mx.isfinite(grad)).item()))

    def test_head_rejects_non_tiled_rows(self):
        with self.assertRaisesRegex(ValueError, "multiple of eight"):
            fake_quantize_output_head(
                mx.zeros((1, 8)),
                mx.zeros((7, 8)),
                mx.zeros((8, 7)),
                (1.0,) * 7,
                (1.0,) * 8,
                intermediate_exponent=0,
            )


if __name__ == "__main__":
    unittest.main()
