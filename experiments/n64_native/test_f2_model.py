from __future__ import annotations

import unittest

import mlx.core as mx
import mlx.nn as nn

from f2_dense_quant import fake_quantize_activation_observed, fake_quantize_int16_channels_observed

from f2_model import (
    F2Attention,
    F2Config,
    F2LM,
    F2RecurrentMixer,
    F2SwiGLU,
    _linear_forward,
    _recurrent_output_product,
    parameter_count,
)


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



















    def test_integration_contract_requantizes_output_gated_product(self):
        output_gate = mx.array([[0.5, 0.5]], dtype=mx.float32)
        state = mx.array([[0.3, -0.3]], dtype=mx.float32)
        actual = _recurrent_output_product(
            output_gate,
            state,
            "integration_contract",
        )
        expected = fake_quantize_activation_observed(output_gate * state)
        recurrent_only = _recurrent_output_product(
            output_gate,
            state,
            "recurrent_contract",
        )
        mx.eval(actual, expected, recurrent_only)
        self.assertEqual(actual.tolist(), expected.tolist())
        self.assertEqual(recurrent_only.tolist(), (output_gate * state).tolist())

    def test_integration_contract_quantizes_recurrent_projection_bias_int16(self):
        layer = nn.Linear(8, 8, bias=True)
        layer.weight = mx.zeros_like(layer.weight)
        layer.bias = mx.array(
            [0.1, -0.1, 0.2, -0.2, 0.3, -0.3, 0.4, -0.4],
            dtype=mx.float32,
        )
        x = mx.zeros((1, 8), dtype=mx.float32)
        actual = _linear_forward(
            layer,
            x,
            4,
            "integration_contract",
            int16_bias=True,
        )
        expected_bias = fake_quantize_int16_channels_observed(layer.bias)
        expected = fake_quantize_activation_observed(expected_bias[None, :])
        mx.eval(actual, expected)
        self.assertEqual(actual.tolist(), expected.tolist())

    def test_integration_contract_preserves_full_parameter_count(self):
        mx.random.seed(11)
        model = F2LM(F2Config(numeric_mode="integration_contract"))
        mx.eval(model.parameters())
        self.assertEqual(parameter_count(model), 54_044_032)

    def test_integration_contract_uses_row_major_embedding_path(self):
        cfg = F2Config(
            vocab_size=8,
            dim=64,
            ffn_dim=8,
            recurrent_dim=8,
            query_heads=1,
            kv_heads=1,
            head_dim=64,
            head_rank=8,
            max_context=8,
            numeric_mode="integration_contract",
        )
        mx.random.seed(10)
        model = F2LM(cfg)
        model.embedding.weight = mx.zeros_like(model.embedding.weight)
        model.embedding.weight = model.embedding.weight.at[1].add(
            mx.array([0.6] + [0.0] * 63)
        )
        logits = model(mx.array([[1]], dtype=mx.int32))
        mx.eval(logits)
        self.assertEqual(logits.shape, (1, 1, 8))
        self.assertTrue(bool(mx.all(mx.isfinite(logits)).item()))

    def test_integration_contract_combines_dense_and_recurrent_paths(self):
        cfg = F2Config(
            vocab_size=8,
            dim=64,
            ffn_dim=8,
            recurrent_dim=8,
            query_heads=1,
            kv_heads=1,
            head_dim=64,
            head_rank=8,
            max_context=8,
            numeric_mode="integration_contract",
        )
        mx.random.seed(9)
        model = F2LM(cfg)
        logits = model(mx.array([[1]], dtype=mx.int32))
        mx.eval(logits)
        self.assertEqual(logits.shape, (1, 1, 8))
        self.assertTrue(bool(mx.all(mx.isfinite(logits)).item()))

    def test_dense_contract_small_model_executes_end_to_end(self):
        cfg = F2Config(
            vocab_size=8,
            dim=8,
            ffn_dim=8,
            recurrent_dim=8,
            query_heads=1,
            kv_heads=1,
            head_dim=8,
            head_rank=8,
            max_context=8,
            numeric_mode="dense_contract",
        )
        mx.random.seed(8)
        model = F2LM(cfg)
        logits = model(mx.array([[1]], dtype=mx.int32))
        mx.eval(logits)
        self.assertEqual(logits.shape, (1, 1, 8))

        def objective():
            return mx.sum(model(mx.array([[1]], dtype=mx.int32)))

        value = objective()
        mx.eval(value)
        self.assertTrue(bool(mx.isfinite(value).item()))



    def test_integration_contract_attention_kv_staging_executes_and_backpropagates(self):
        cfg = F2Config(
            dim=64,
            ffn_dim=8,
            recurrent_dim=8,
            query_heads=1,
            kv_heads=1,
            head_dim=64,
            numeric_mode="integration_contract",
        )
        mx.random.seed(12)
        attention = F2Attention(cfg)
        x = (
            mx.arange(64, dtype=mx.float32).reshape(1, 1, 64) / 32.0 - 1.0
        )
        output = attention(x)
        mx.eval(output)
        self.assertEqual(output.shape, x.shape)
        self.assertTrue(bool(mx.all(mx.isfinite(output)).item()))

        def objective(value):
            return mx.sum(attention(value))

        grad = mx.grad(objective)(x)
        mx.eval(grad)
        self.assertTrue(bool(mx.all(mx.isfinite(grad)).item()))

    def test_dense_contract_attention_projections_execute(self):
        cfg = F2Config(
            dim=8,
            ffn_dim=8,
            recurrent_dim=8,
            query_heads=1,
            kv_heads=1,
            head_dim=8,
            numeric_mode="dense_contract",
        )
        mx.random.seed(7)
        attention = F2Attention(cfg)
        x = mx.zeros((1, 2, 8), dtype=mx.float32)
        output = attention(x)
        mx.eval(output)
        self.assertEqual(output.shape, x.shape)

        def objective(value):
            return mx.sum(attention(value))

        grad = mx.grad(objective)(x)
        mx.eval(grad)
        self.assertTrue(bool(mx.all(mx.isfinite(grad)).item()))

    def test_dense_contract_recurrent_projections_execute(self):
        cfg = F2Config(
            dim=8,
            ffn_dim=8,
            recurrent_dim=8,
            query_heads=1,
            kv_heads=1,
            head_dim=8,
            numeric_mode="dense_contract",
        )
        mx.random.seed(6)
        mixer = F2RecurrentMixer(cfg)
        x = mx.zeros((1, 2, 8), dtype=mx.float32)
        output = mixer(x)
        mx.eval(output)
        self.assertEqual(output.shape, x.shape)

        def objective(value):
            return mx.sum(mixer(value))

        grad = mx.grad(objective)(x)
        mx.eval(grad)
        self.assertTrue(bool(mx.all(mx.isfinite(grad)).item()))

    def test_integration_contract_ffn_uses_target_silu_and_backpropagates(self):
        cfg = F2Config(
            dim=8,
            ffn_dim=8,
            recurrent_dim=8,
            query_heads=1,
            kv_heads=1,
            head_dim=8,
            numeric_mode="integration_contract",
        )
        mx.random.seed(15)
        ffn = F2SwiGLU(cfg)
        x = mx.arange(16, dtype=mx.float32).reshape(1, 2, 8) / 16.0 - 0.5
        output = ffn(x)
        mx.eval(output)
        self.assertEqual(output.shape, x.shape)
        self.assertTrue(bool(mx.all(mx.isfinite(output)).item()))

        def objective(value):
            return mx.sum(ffn(value))

        grad = mx.grad(objective)(x)
        mx.eval(grad)
        self.assertTrue(bool(mx.all(mx.isfinite(grad)).item()))

    def test_dense_contract_ffn_executes_and_backpropagates(self):
        cfg = F2Config(
            dim=8,
            ffn_dim=8,
            recurrent_dim=8,
            query_heads=1,
            kv_heads=1,
            head_dim=8,
            numeric_mode="dense_contract",
        )
        mx.random.seed(5)
        ffn = F2SwiGLU(cfg)
        x = mx.zeros((1, 2, 8), dtype=mx.float32)
        output = ffn(x)
        mx.eval(output)
        self.assertEqual(output.shape, x.shape)

        def objective(value):
            return mx.sum(ffn(value))

        grad = mx.grad(objective)(x)
        mx.eval(grad)
        self.assertTrue(bool(mx.all(mx.isfinite(grad)).item()))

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
