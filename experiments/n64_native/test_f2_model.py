from __future__ import annotations

import unittest

import mlx.core as mx

from f2_model import F2Config, F2LM, parameter_count


class F2ModelTests(unittest.TestCase):
    def test_exact_v1_block_schedule(self):
        cfg = F2Config()
        self.assertEqual(
            cfg.layer_types(),
            ("recurrent", "recurrent", "recurrent", "attention") * 5,
        )

    def test_parameter_count_matches_candidate_manifest(self):
        mx.random.seed(1)
        model = F2LM()
        mx.eval(model.parameters())
        self.assertEqual(parameter_count(model), 54_044_032)

    def test_forward_shape(self):
        mx.random.seed(2)
        model = F2LM()
        tokens = mx.array([[1, 2]], dtype=mx.int32)
        logits = model(tokens)
        mx.eval(logits)
        self.assertEqual(logits.shape, (1, 2, 32768))


if __name__ == "__main__":
    unittest.main()
