"""Top-1 MoE routing must give the router a task-loss gradient (W5 X3/X4 fault diagnosis, 2026-10-20).

With top_k=1 the gate weight is renormalised to exactly 1.0, so cross-entropy has no path to the router; only the
balance/z aux terms train it. moe_top1_raw_gate=True (default False, legacy) keeps the raw gate prob (arm D).
Set T64CS_HYBRID_PATH to test a patched copy of t64cs_hybrid.py.
"""
import importlib.util
import os
import sys
import unittest

import torch
import torch.nn.functional as F


def _load():
    p = os.environ.get("T64CS_HYBRID_PATH")
    if not p:
        from experiments.t64_quality import t64cs_hybrid as m
        return m
    spec = importlib.util.spec_from_file_location("t64cs_hybrid_patched", p)
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m


class Top1RouterGrad(unittest.TestCase):
    def _ce_router_grad(self, source: str, raw_gate: bool = True) -> float:
        m = _load()
        torch.manual_seed(0)
        cfg = m.T64CSConfig(vocab_size=64, d_model=32, n_heads=2, n_kv_heads=1, head_dim=16, max_seq_len=16,
                            n_physical_layers=1, loops=2, shared_ffn_hidden=32, num_experts=4, expert_ffn_hidden=32,
                            top_k=1, route_mode="per_layer", use_engram=False, moe_route_source=source,
                            capacity_factor=4.0, moe_top1_raw_gate=raw_gate)
        model = m.T64CSHybrid(cfg).train()
        x = torch.randint(0, 64, (2, 16))
        logits, _aux = model(x)
        F.cross_entropy(logits.reshape(-1, 64), x.reshape(-1)).backward()  # CE only, aux excluded
        g = sum(float(r.weight.grad.norm()) if r.weight.grad is not None else 0.0 for r in model.routers)
        return g

    def test_current_route_gets_ce_gradient(self):
        self.assertGreater(self._ce_router_grad("current"), 1e-6)

    def test_prev_token_route_gets_ce_gradient(self):
        self.assertGreater(self._ce_router_grad("prev_token"), 1e-6)

    def test_default_off_keeps_legacy_renormalised_gate(self):
        self.assertLess(self._ce_router_grad("current", raw_gate=False), 1e-6)
        self.assertLess(self._ce_router_grad("prev_token", raw_gate=False), 1e-6)


if __name__ == "__main__":
    unittest.main()
