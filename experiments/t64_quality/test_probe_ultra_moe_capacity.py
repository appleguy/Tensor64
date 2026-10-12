"""Synthetic CPU tests: expert capacity monotonic, inference no drops."""
from __future__ import annotations
import unittest
import torch

from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid
from experiments.t64_quality.probe_ultra_moe_capacity import CAPS, ARMS


class CapacityTests(unittest.TestCase):
    def test_bounds_and_mode(self):
        self.assertEqual(len(ARMS), 4)
        self.assertEqual(CAPS, tuple(sorted(CAPS)))
        self.assertLess(CAPS[0], CAPS[-1])

    def test_capacity_effect_deterministic_without_training(self):
        torch.manual_seed(1996)
        cfg = T64CSConfig(
            vocab_size=256, d_model=64, n_heads=2, n_kv_heads=1,
            head_dim=32, max_seq_len=64, n_physical_layers=2,
            loops=2, shared_ffn_hidden=64, expert_ffn_hidden=64,
            num_experts=4, top_k=2, route_mode="per_layer",
            use_moe=True, use_engram=False,
        )
        model = T64CSHybrid(cfg).train()
        inp = torch.randint(0, 256, (2, 16))
        drops = []
        with torch.no_grad():
            for cap in CAPS:
                model.cfg.capacity_factor = cap
                out, _ = model(inp)
                self.assertTrue(torch.isfinite(out).all())
                drops.append(model.last_stats["expert_drop_frac"])
            model.eval()
            _, _ = model(inp)
            self.assertEqual(model.last_stats["expert_drop_frac"], 0.0)
        self.assertTrue(all(a + 1e-8 >= b for a, b in zip(drops, drops[1:])), drops)


if __name__ == "__main__":
    unittest.main()
