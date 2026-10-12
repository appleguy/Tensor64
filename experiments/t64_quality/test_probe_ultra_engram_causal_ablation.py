"""Engram memory ablation mechanics; no private files or production checkpoints."""
from __future__ import annotations
import unittest
import torch

from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid
from experiments.t64_quality.probe_ultra_engram_causal_ablation import (
    prepare_batch, ARMS, DEFAULT_ARMS
)


class EngramCausalMechanics(unittest.TestCase):
    def test_injection_removed_only_temporarily(self):
        cfg = T64CSConfig(
            vocab_size=256, d_model=64, n_heads=2, n_kv_heads=1, head_dim=32,
            max_seq_len=64, shared_ffn_hidden=64, n_physical_layers=2,
            loops=2, use_engram=True, use_moe=False, engram_slots=101,
            engram_dim=32, kv_share_loops=True,
        )
        torch.manual_seed(1996)
        model = T64CSHybrid(cfg).eval()
        x = torch.randint(0, 256, (2, 16))
        with torch.no_grad():
            logits_on,_ = model(x)
            gate = model.last_stats["engram_gate_mean"]
            ref = model.engram
            model.engram = None
            logits_off,_ = model(x)
            model.engram = ref
            logits_restored,_ = model(x)
        self.assertEqual(model.engram, ref)
        self.assertGreater(gate, 0)
        self.assertLess(gate, 1)
        self.assertGreater((logits_on - logits_off).abs().max().item(), 1e-9)
        self.assertTrue(torch.equal(logits_on, logits_restored))

    def test_input_shape_restrictions(self):
        with self.assertRaises(ValueError):
            prepare_batch(None, batch=20, seq=128)
        with self.assertRaises(ValueError):
            prepare_batch(None, batch=2, seq=512)
        self.assertEqual(len(DEFAULT_ARMS), 2)
        self.assertEqual(len(ARMS), 4)


if __name__ == "__main__":
    unittest.main()
