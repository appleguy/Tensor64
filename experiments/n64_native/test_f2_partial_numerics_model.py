from __future__ import annotations

import unittest

import mlx.core as mx
import mlx.nn as nn

from f2_partial_numerics_model import (
    F2PartialNumericsLM,
    F2PartialNumericsRecurrentMixer,
    parameter_count,
)
from f2_model import F2Config


class F2PartialNumericsModelTests(unittest.TestCase):
    def test_parameter_count_remains_exact_candidate_topology(self):
        mx.random.seed(11)
        model = F2PartialNumericsLM()
        mx.eval(model.parameters())
        self.assertEqual(parameter_count(model), 54_044_032)

    def test_forward_shape(self):
        mx.random.seed(12)
        model = F2PartialNumericsLM()
        logits = model(mx.array([[1, 2]], dtype=mx.int32))
        mx.eval(logits)
        self.assertEqual(logits.shape, (1, 2, 32768))

    def test_recurrent_probe_backpropagates_through_exact_state_forward(self):
        mx.random.seed(13)
        mixer = F2PartialNumericsRecurrentMixer(F2Config())
        x = mx.zeros((1, 2, 384), dtype=mx.float32)

        def objective(value):
            return mx.sum(mixer(value))

        grad = mx.grad(objective)(x)
        mx.eval(grad)
        self.assertEqual(grad.shape, x.shape)
        self.assertTrue(bool(mx.all(mx.isfinite(grad)).item()))


if __name__ == "__main__":
    unittest.main()
