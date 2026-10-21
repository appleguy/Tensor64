"""L18 adoption step 3: CPU smoke tests for NorMuon across architectures 1-4 (and MoE legacy/static).

Verifies for each tiny architecture:
1. 5 steps of build_optimizer("normuon", ...) on CPU with finite and decreasing losses.
2. state_dict() -> fresh optimizer load_state_dict() -> next-step loss equal to 6 places.
"""
from __future__ import annotations

import copy
import unittest

import torch

from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid
from experiments.t64_quality.train_t64cs import build_optimizer, param_groups


class TestOptimizerNorMuonArchs(unittest.TestCase):
    def _assert_trains_finite_and_roundtrips(self, name: str, cfg: T64CSConfig, dispatch: str = "legacy", steps: int = 5):
        torch.manual_seed(0)
        m = T64CSHybrid(cfg)
        if cfg.use_moe:
            m.moe_dispatch = dispatch
            for b in m.blocks:
                if b.experts is not None:
                    b.experts.dispatch_mode = dispatch

        x = torch.randint(0, cfg.vocab_size, (4, 33))
        opt = build_optimizer("normuon", param_groups(m, 0.1, 5.0), 1e-3, 0.1, 1.0, False)

        def _loss(model):
            out = model(x[:, :-1])
            logits = out[0] if isinstance(out, tuple) else out
            return torch.nn.functional.cross_entropy(logits.reshape(-1, cfg.vocab_size), x[:, 1:].reshape(-1))

        ls = []
        for _ in range(steps):
            l = _loss(m)
            opt.zero_grad()
            l.backward()
            opt.step()
            ls.append(float(l))

        self.assertTrue(all(map(torch.isfinite, map(torch.tensor, ls))), f"{name}: non-finite losses {ls}")
        self.assertLess(ls[-1], ls[0], f"{name}: loss did not decrease ({ls[0]} -> {ls[-1]})")
        self.assertGreater(len(opt.matrix.param_groups[0]["params"]), 0, f"{name}: no matrix params")
        self.assertTrue(all(p.ndim == 2 for p in opt.matrix.param_groups[0]["params"]), f"{name}: non-2D param in matrix group")

        sd = opt.state_dict()
        m2 = copy.deepcopy(m)
        opt2 = build_optimizer("normuon", param_groups(m2, 0.1, 5.0), 1e-3, 0.1, 1.0, False)
        opt2.load_state_dict(sd)

        l1 = _loss(m)
        opt.zero_grad()
        l1.backward()
        opt.step()

        l2 = _loss(m2)
        opt2.zero_grad()
        l2.backward()
        opt2.step()

        self.assertAlmostEqual(float(l1), float(l2), places=6, msg=f"{name}: state_dict roundtrip mismatch")

    def test_arch1_dense_looped_engram_v2(self):
        cfg = T64CSConfig(
            vocab_size=512,
            max_seq_len=64,
            d_model=64,
            n_heads=4,
            n_kv_heads=2,
            head_dim=16,
            n_physical_layers=2,
            loops=2,
            shared_ffn_hidden=128,
            use_engram=False,
            use_moe=False,
            engram_v2={"orders": [2, 3], "heads": 2, "d_head": 16, "rows": [257, 509], "table_bits": 4, "seed": 0},
        )
        self._assert_trains_finite_and_roundtrips("arch1_dense_engram_v2", cfg)

    def test_arch2a_moe_8x512_legacy_dispatch(self):
        cfg = T64CSConfig(
            vocab_size=512,
            max_seq_len=64,
            d_model=64,
            n_heads=4,
            n_kv_heads=2,
            head_dim=16,
            n_physical_layers=2,
            loops=2,
            shared_ffn_hidden=64,
            use_engram=False,
            use_moe=True,
            num_experts=4,
            expert_ffn_hidden=64,
            top_k=1,
            route_mode="per_layer",
            moe_route_source="prev_token_early",
            engram_v2={"orders": [2, 3], "heads": 2, "d_head": 16, "rows": [257, 509], "table_bits": 4, "seed": 0},
        )
        self._assert_trains_finite_and_roundtrips("arch2a_moe_legacy", cfg, dispatch="legacy")

    def test_arch2b_moe_8x512_static_dispatch(self):
        cfg = T64CSConfig(
            vocab_size=512,
            max_seq_len=64,
            d_model=64,
            n_heads=4,
            n_kv_heads=2,
            head_dim=16,
            n_physical_layers=2,
            loops=2,
            shared_ffn_hidden=64,
            use_engram=False,
            use_moe=True,
            num_experts=4,
            expert_ffn_hidden=64,
            top_k=1,
            route_mode="per_layer",
            moe_route_source="prev_token_early",
            engram_v2={"orders": [2, 3], "heads": 2, "d_head": 16, "rows": [257, 509], "table_bits": 4, "seed": 0},
        )
        self._assert_trains_finite_and_roundtrips("arch2b_moe_static", cfg, dispatch="static")

    def test_arch3_engram_v1(self):
        cfg = T64CSConfig(
            vocab_size=512,
            max_seq_len=64,
            d_model=64,
            n_heads=4,
            n_kv_heads=2,
            head_dim=16,
            n_physical_layers=2,
            loops=2,
            shared_ffn_hidden=128,
            use_engram=True,
            engram_slots=509,
            engram_dim=32,
            engram_v2=None,
            use_moe=False,
        )
        self._assert_trains_finite_and_roundtrips("arch3_engram_v1", cfg)

    def test_arch4_817M_scaled_engram_v2(self):
        cfg = T64CSConfig(
            vocab_size=512,
            max_seq_len=64,
            d_model=64,
            n_heads=4,
            n_kv_heads=2,
            head_dim=16,
            n_physical_layers=2,
            loops=2,
            shared_ffn_hidden=128,
            use_engram=False,
            use_moe=False,
            engram_v2={"orders": [2, 3], "heads": 2, "d_head": 16, "rows": [1021, 2039], "table_bits": 4, "seed": 0},
        )
        self._assert_trains_finite_and_roundtrips("arch4_scaled_engram", cfg)


if __name__ == "__main__":
    unittest.main()
