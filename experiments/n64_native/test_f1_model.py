from __future__ import annotations

import json
from pathlib import Path
import unittest

import mlx.core as mx

from f1_model import F1Config, F1LM, F1MambaMixer, parameter_count


EXPECTED_PARAMETER_COUNT = 48_315_200
EXPECTED_SMALL_PARAMETER_COUNT = 47_936


class F1ModelTests(unittest.TestCase):
    def test_default_geometry_matches_candidate(self):
        cfg = F1Config()
        cfg.validate()
        self.assertEqual(cfg.layers, 12)
        self.assertEqual(cfg.dim, 512)
        self.assertEqual(cfg.ffn_dim, 512)
        self.assertEqual(cfg.mamba_inner, 512)
        self.assertEqual(cfg.mamba_state, 32)
        self.assertEqual(cfg.mamba_heads, 16)
        self.assertEqual(cfg.query_heads, 8)
        self.assertEqual(cfg.kv_heads, 2)
        self.assertEqual(cfg.head_rank, 128)

    def test_parameter_count_matches_candidate_manifest(self):
        candidate_path = (
            Path(__file__).resolve().parents[2]
            / "codesign/candidates/n64-native-v1/f1/candidate.json"
        )
        candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
        mx.random.seed(1)
        model = F1LM()
        mx.eval(model.parameters())
        actual = parameter_count(model)
        self.assertEqual(actual, EXPECTED_PARAMETER_COUNT)
        self.assertEqual(actual, candidate["training"]["parameter_count"])
        self.assertEqual(candidate["architecture"]["hidden_size"], model.cfg.dim)
        self.assertEqual(candidate["architecture"]["logical_layer_count"], model.cfg.layers)
        self.assertEqual(candidate["architecture"]["vocabulary_size"], model.cfg.vocab_size)
        self.assertEqual(
            candidate["architecture"]["block_groups"][0]["ffn_hidden_size"],
            model.cfg.ffn_dim,
        )

    def test_small_parameter_ledger_matches_manifest(self):
        cfg = F1Config()
        per_layer = (
            2 * cfg.dim
            + (cfg.mamba_inner + 2 * cfg.mamba_state) * cfg.conv_kernel
            + (cfg.mamba_inner + 2 * cfg.mamba_state)
            + 3 * cfg.mamba_heads
        )
        total = cfg.layers * per_layer + cfg.dim
        self.assertEqual(per_layer, 3_952)
        self.assertEqual(total, EXPECTED_SMALL_PARAMETER_COUNT)

    def test_mamba_projection_geometry_matches_candidate(self):
        mx.random.seed(2)
        mixer = F1MambaMixer(F1Config())
        self.assertEqual(mixer.in_proj.weight.shape, (1104, 512))
        self.assertEqual(mixer.out_proj.weight.shape, (512, 512))
        self.assertEqual(mixer.conv_kernel.shape, (576, 4))

    def test_forward_shape(self):
        mx.random.seed(3)
        model = F1LM()
        tokens = mx.array([[1, 2]], dtype=mx.int32)
        logits = model(tokens)
        mx.eval(logits)
        self.assertEqual(logits.shape, (1, 2, 32768))
        self.assertTrue(bool(mx.all(mx.isfinite(logits)).item()))


if __name__ == "__main__":
    unittest.main()
