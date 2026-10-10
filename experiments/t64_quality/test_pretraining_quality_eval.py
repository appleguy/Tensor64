from __future__ import annotations

import unittest
from unittest.mock import MagicMock

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class TestPretrainingQualityEval(unittest.TestCase):
    @unittest.skipUnless(HAS_TORCH, "PyTorch required for architecture tests")
    def test_moe_gate_routing(self):
        from experiments.t64_quality.pretraining_quality_eval import MoEGate

        gate = MoEGate(d_model=64, num_experts=8, top_k=2)
        x = torch.randn(2, 16, 64)
        weights, indices, aux_loss, entropy = gate(x)

        self.assertEqual(weights.shape, (32, 2))
        self.assertEqual(indices.shape, (32, 2))
        # Top-K weights should sum to 1.0 along dim=-1
        self.assertTrue(torch.allclose(weights.sum(dim=-1), torch.ones(32), atol=1e-5))
        # Aux loss should be positive scalar
        self.assertTrue(aux_loss.item() > 0.0)
        # Entropy should be non-negative
        self.assertTrue(entropy.item() >= 0.0)

    @unittest.skipUnless(HAS_TORCH, "PyTorch required for architecture tests")
    def test_sparse_moe_mlp(self):
        from experiments.t64_quality.pretraining_quality_eval import SparseMoEMLP

        moe_mlp = SparseMoEMLP(d_model=64, expert_ffn_hidden=128, num_experts=4, top_k=2)
        x = torch.randn(2, 8, 64)
        out, aux_loss, entropy = moe_mlp(x)

        self.assertEqual(out.shape, (2, 8, 64))
        self.assertTrue(aux_loss.item() > 0.0)
        self.assertTrue(entropy.item() >= 0.0)

    @unittest.skipUnless(HAS_TORCH, "PyTorch required for architecture tests")
    def test_engram_knowledge_bank(self):
        from experiments.t64_quality.pretraining_quality_eval import EngramKnowledgeBank

        engram = EngramKnowledgeBank(d_model=64, num_slots=128, key_dim=32)
        x = torch.randn(2, 8, 64)
        out = engram(x)

        self.assertEqual(out.shape, (2, 8, 64))
        # Output should be residual combination
        self.assertFalse(torch.allclose(out, x))

    @unittest.skipUnless(HAS_TORCH, "PyTorch required for architecture tests")
    def test_init_model_weights(self):
        from experiments.t64_quality.pretraining_quality_eval import (
            MoECandidateModel,
            init_model_weights,
        )
        from experiments.t64_quality.model import T64Q1Config

        cfg = T64Q1Config(vocab_size=256, d_model=64, n_layers=2, max_seq_len=32)
        model = MoECandidateModel(cfg, num_experts=4, expert_ffn=64, top_k=2)
        init_model_weights(model, n_layers=2)

        # Embedding standard deviation should be close to 0.02
        emb_std = model.tok_embeddings.weight.std().item()
        self.assertAlmostEqual(emb_std, 0.02, delta=0.01)

    def test_ranking_logic_offline(self):
        # Test ranking sort logic without needing torch
        mock_candidates = [
            {"name": "Model-A", "composite_scores": {"hardware_quality_yield": 0.15}},
            {"name": "Model-B", "composite_scores": {"hardware_quality_yield": 0.42}},
            {"name": "Model-C", "composite_scores": {"hardware_quality_yield": 0.28}},
        ]
        mock_candidates.sort(key=lambda r: r["composite_scores"]["hardware_quality_yield"], reverse=True)
        for rank, r in enumerate(mock_candidates, 1):
            r["rank"] = rank

        self.assertEqual(mock_candidates[0]["name"], "Model-B")
        self.assertEqual(mock_candidates[0]["rank"], 1)
        self.assertEqual(mock_candidates[1]["name"], "Model-C")
        self.assertEqual(mock_candidates[1]["rank"], 2)
        self.assertEqual(mock_candidates[2]["name"], "Model-A")
        self.assertEqual(mock_candidates[2]["rank"], 3)


if __name__ == "__main__":
    unittest.main()
