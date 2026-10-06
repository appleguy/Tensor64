from __future__ import annotations

import unittest

import mlx.core as mx

from f2_model import F2Config, F2LM, F2RecurrentMixer, parameter_count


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


    def test_recurrent_contract_mode_preserves_parameter_topology(self):
        mx.random.seed(3)
        float_model = F2LM(F2Config())
        contract_model = F2LM(F2Config(numeric_mode="recurrent_contract"))
        mx.eval(float_model.parameters(), contract_model.parameters())
        self.assertEqual(parameter_count(float_model), parameter_count(contract_model))
        self.assertEqual(parameter_count(contract_model), 54_044_032)

    def test_recurrent_contract_mode_executes(self):
        mx.random.seed(4)
        mixer = F2RecurrentMixer(F2Config(numeric_mode="recurrent_contract"))
        output = mixer(mx.zeros((1, 2, 384), dtype=mx.float32))
        mx.eval(output)
        self.assertEqual(output.shape, (1, 2, 384))

    def test_invalid_numeric_mode_fails_closed(self):
        mixer = F2RecurrentMixer(F2Config(numeric_mode="unknown"))
        with self.assertRaisesRegex(ValueError, "unsupported F2 numeric mode"):
            mixer(mx.zeros((1, 1, 384), dtype=mx.float32))

    def test_forward_shape(self):
        mx.random.seed(2)
        model = F2LM()
        tokens = mx.array([[1, 2]], dtype=mx.int32)
        logits = model(tokens)
        mx.eval(logits)
        self.assertEqual(logits.shape, (1, 2, 32768))


if __name__ == "__main__":
    unittest.main()
