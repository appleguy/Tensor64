#!/usr/bin/env python3
"""Tests for T64CSConfig.mask_padding_in_routing (SCO-825). CPU-only, no GPU.

Covers, on the same reduced geometry as the SCO-635 router-capacity probe
(identical MoE shape, 1/3 valid / 2/3 PAD padded cells):

- flag off reproduces the probe's readiness drop 0.5658 (n=192, f=2.0,
  mean over seeds 0-4) and keeps legacy call signatures, so the probe's
  fixed-signature _route wrapper keeps working;
- pool-level masked dispatch: pads are never dispatched (exact zero
  output), pads take no capacity slot, and the drop metric counts valid
  assignments only;
- zeroed-router exact parity with the flag on: capacity comes from the
  valid count (f=2.0 -> C=13 -> drop 51/64; f=1.0 -> C=7 -> drop 57/64);
- per-call telemetry reconciliation with the flag on: the mean per-call
  sum_e (valid_count_e - C)+ / n_valid equals last_stats within 1e-6;
- an all-valid batch is bitwise identical between flag off and on.

Run:  /opt/homebrew/bin/python3.11 -B -m unittest -v test_t64cs_pad_mask_v1
"""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from experiments.t64_quality.t64cs_hybrid import (  # noqa: E402
    StreamedExpertPool, T64CSConfig, T64CSHybrid,
)

torch.set_num_threads(4)

# --- geometry: identical to router_capacity_probe_v1.MOE_SHAPE ---
MOE_SHAPE = dict(
    vocab_size=256,
    d_model=64,  # reduced hidden; identical router/dispatch shape
    n_heads=2, n_kv_heads=1, head_dim=32,
    max_seq_len=512,
    n_physical_layers=2, loops=2, n_groups=5,  # 10 routers, route at r==0
    shared_ffn_hidden=64,
    num_experts=10, expert_ffn_hidden=64,
    top_k=1,
    use_moe=True, use_engram=False,
    route_mode="per_layer",
    moe_route_source="prev_token_early",
    moe_top1_raw_gate=True,
)
SEEDS = (0, 1, 2, 3, 4)
PAD_ID = 1
E = 10


def build_model(seed: int, flag: bool) -> T64CSHybrid:
    torch.manual_seed(seed)
    return T64CSHybrid(T64CSConfig(capacity_factor=2.0,
                                   mask_padding_in_routing=flag, **MOE_SHAPE))


def make_input(n: int, mode: str, seed: int):
    """Same input generator as the SCO-635 probe (seed*100003+n)."""
    g = torch.Generator().manual_seed(seed * 100003 + n)
    if n == 1024:
        b, s = 2, 512
    elif n <= 512:
        b, s = 1, n
    elif n == 2048:
        b, s = 4, 512
    else:
        b, s = 16, 512
    x = torch.randint(2, 256, (b, s), generator=g)
    valid = torch.ones(b, s, dtype=torch.bool)
    if mode == "padded":
        m_r = math.ceil(s / 3)
        x[:, m_r:] = PAD_ID
        valid[:, m_r:] = False
    return x, valid


class FixedSignatureRouteCapture:
    """The exact wrapper shape from the SCO-635 probe (fixed signature).

    Must keep working with the flag off: forward passes no extra kwarg."""

    def __init__(self, model: T64CSHybrid):
        self.model = model
        self.calls = []

    def __enter__(self):
        self.original = self.model._route

        def wrapped(router, h, collect_stats=True):
            idx, w, balance, z, pt = self.original(router, h, collect_stats=collect_stats)
            self.calls.append(idx.detach().cpu().clone())
            return idx, w, balance, z, pt

        self.model._route = wrapped
        return self

    def __exit__(self, *exc):
        del self.model._route


class KwargsRouteCapture:
    """Read-only wrapper that forwards any extra kwargs (flag on)."""

    def __init__(self, model: T64CSHybrid):
        self.model = model
        self.calls = []

    def __enter__(self):
        self.original = self.model._route

        def wrapped(router, h, collect_stats=True, **kw):
            idx, w, balance, z, pt = self.original(router, h, collect_stats=collect_stats, **kw)
            self.calls.append(idx.detach().cpu().clone())
            return idx, w, balance, z, pt

        self.model._route = wrapped
        return self

    def __exit__(self, *exc):
        del self.model._route


class TestFlagOffLegacy(unittest.TestCase):
    def test_flag_off_reproduces_probe_readiness_drop(self):
        """n=192, f=2.0, 1/3 valid / 2/3 PAD: mean over seeds 0-4 must stay
        0.5658 (HOST value measured by the SCO-635 probe at main)."""
        drops = []
        for seed in SEEDS:
            m = build_model(seed, flag=False)
            m.train()
            x, _ = make_input(192, "padded", seed)
            with torch.no_grad():
                m(x)
            d = float(m.last_stats["expert_drop_frac"])
            self.assertGreaterEqual(d, 0.0)
            self.assertLessEqual(d, 1.0)
            drops.append(d)
        mean = sum(drops) / len(drops)
        self.assertAlmostEqual(mean, 0.5658, delta=0.005)

    def test_flag_off_probe_fixed_signature_wrapper_still_works(self):
        """Monkeypatch compatibility: the probe's fixed-signature wrapper
        (no **kwargs) must not raise with the flag off."""
        m = build_model(0, flag=False)
        m.train()
        x, _ = make_input(192, "padded", 0)
        with FixedSignatureRouteCapture(m) as cap:
            with torch.no_grad():
                m(x)
        self.assertEqual(len(cap.calls), 10)


class TestPoolMaskedDispatch(unittest.TestCase):
    """Deterministic pool-level checks (2 experts, everything routed to 0)."""

    def setUp(self):
        torch.manual_seed(0)
        self.pool = StreamedExpertPool(d_model=4, hidden=8, num_experts=2)
        # The pool leaves its weights uninitialized (torch.empty); set
        # deterministic values so expert outputs are nonzero and reproducible.
        with torch.no_grad():
            self.pool.w_gate_up.data.uniform_(-1.0, 1.0)
            self.pool.w_down.data.uniform_(-1.0, 1.0)
        self.x = torch.arange(24, dtype=torch.float32).reshape(6, 4)
        self.idx = torch.zeros(6, 1, dtype=torch.long)
        self.w = torch.ones(6, 1)

    def test_pads_never_dispatched_and_take_no_slot(self):
        valid = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.bool)
        y_off, d_off = self.pool(self.x, self.idx, self.w, capacity=3)
        y_on, d_on = self.pool(self.x, self.idx, self.w, capacity=3, valid=valid)
        # masked: pads get exact zero output, all three valid rows dispatched
        self.assertTrue(torch.equal(y_on[:3], self.x.new_zeros(3, 4)))
        self.assertGreater(y_on[3:].abs().sum().item(), 0.0)
        # unmasked: the leading pads steal all three slots
        self.assertGreater(y_off[:3].abs().sum().item(), 0.0)
        self.assertTrue(torch.equal(y_off[3:], self.x.new_zeros(3, 4)))
        # the metric counts valid assignments only
        self.assertEqual(float(d_on), 0.0)
        self.assertAlmostEqual(float(d_off), 0.5, delta=1e-6)

    def test_interleaved_pads_take_no_slot(self):
        valid = torch.tensor([0, 1, 0, 0, 1, 0], dtype=torch.bool)  # valid rows 1 and 4
        y_off, d_off = self.pool(self.x, self.idx, self.w, capacity=2)
        y_on, d_on = self.pool(self.x, self.idx, self.w, capacity=2, valid=valid)
        # both valid rows kept although a pad precedes row 4: no slot stolen
        self.assertEqual(float(d_on), 0.0)
        self.assertGreater(y_on[4].abs().sum().item(), 0.0)
        self.assertTrue(torch.equal(y_off[4], self.x.new_zeros(4)))
        self.assertAlmostEqual(float(d_off), 4.0 / 6.0, delta=1e-6)

    def test_valid_outputs_unchanged_when_pads_after_kept_rows(self):
        valid = torch.tensor([1, 1, 0, 0, 0, 0], dtype=torch.bool)
        y_off, d_off = self.pool(self.x, self.idx, self.w, capacity=2)
        y_on, d_on = self.pool(self.x, self.idx, self.w, capacity=2, valid=valid)
        # same rows kept in both modes -> bitwise identical outputs
        self.assertTrue(torch.equal(y_on, y_off))
        self.assertEqual(float(d_on), 0.0)
        self.assertAlmostEqual(float(d_off), 4.0 / 6.0, delta=1e-6)


class TestZeroedRouterParity(unittest.TestCase):
    """Zeroed routers -> every position ties to expert 0: exact arithmetic."""

    def _run(self, f: float, flag: bool) -> dict:
        torch.manual_seed(0)
        m = T64CSHybrid(T64CSConfig(capacity_factor=f,
                                    mask_padding_in_routing=flag, **MOE_SHAPE))
        for r in m.routers:
            r.weight.data.zero_()
        x, valid = make_input(192, "padded", 0)
        self.assertEqual(int(valid.sum()), 64)
        m.train()
        with torch.no_grad():
            m(x)
        return dict(m.last_stats)

    def test_flag_on_capacity_from_valid_count_exact(self):
        # 64 valid positions, all expert 0.
        # f=2.0: C = ceil(2.0*64/10) = 13 -> drop 51/64 = 0.796875 (exact)
        stats = self._run(2.0, True)
        self.assertEqual(float(stats["expert_drop_frac"]), 0.796875)
        # f=1.0: C = ceil(1.0*64/10) = 7 -> drop 57/64 = 0.890625 (exact).
        # Flag off at f=1.0 would use C = ceil(192/10) = 20 over 192 ->
        # 172/192, so this pins capacity to the valid count.
        stats = self._run(1.0, True)
        self.assertEqual(float(stats["expert_drop_frac"]), 0.890625)

    def test_flag_off_uses_full_n(self):
        stats = self._run(1.0, False)
        self.assertAlmostEqual(float(stats["expert_drop_frac"]),
                               (192 - 20) / 192, delta=1e-6)


class TestReconcileFlagOn(unittest.TestCase):
    def test_per_call_sum_matches_telemetry(self):
        """Mean per-call sum_e (valid_count_e - C)+ / n_valid must equal
        last_stats expert_drop_frac within 1e-6 (C from the valid count)."""
        m = build_model(0, flag=True)
        m.train()
        x, valid = make_input(192, "padded", 0)
        mv = int(valid.sum())  # 64
        C = max(1, math.ceil(2.0 * mv * 1 / E))  # 13
        with KwargsRouteCapture(m) as cap:
            with torch.no_grad():
                m(x)
        self.assertEqual(len(cap.calls), 10)
        v = valid.reshape(-1).numpy()
        per_call = []
        for idx in cap.calls:
            ids = idx.reshape(-1).numpy()
            vc = np.bincount(ids[v], minlength=E)
            per_call.append(float(np.maximum(vc - C, 0).sum()) / mv)
        mean = float(np.mean(per_call))
        self.assertAlmostEqual(mean, float(m.last_stats["expert_drop_frac"]),
                               delta=1e-6)


class TestAllValidParity(unittest.TestCase):
    def test_all_valid_bitwise_identical(self):
        torch.manual_seed(0)
        m = T64CSHybrid(T64CSConfig(capacity_factor=2.0, **MOE_SHAPE))
        m.train()
        x, valid = make_input(192, "full", 0)
        self.assertTrue(bool(valid.all()))
        m.cfg.mask_padding_in_routing = False
        with torch.no_grad():
            logits_off, aux_off = m(x)
            h_off, aux_off_h, hw_off = m(x, return_head_features=True)
            stats_off = dict(m.last_stats)
        m.cfg.mask_padding_in_routing = True
        with torch.no_grad():
            logits_on, aux_on = m(x)
            h_on, aux_on_h, hw_on = m(x, return_head_features=True)
            stats_on = dict(m.last_stats)
        self.assertTrue(torch.equal(logits_off, logits_on))
        self.assertTrue(torch.equal(h_off, h_on))
        self.assertEqual(len(hw_off), len(hw_on))
        for a, bb in zip(hw_off, hw_on):
            self.assertTrue(torch.equal(a, bb))
        self.assertEqual(float(aux_off), float(aux_on))
        self.assertEqual(float(aux_off_h), float(aux_on_h))
        for key in ("expert_drop_frac", "router_balance", "router_z",
                    "moe_ptop_mean", "moe_expert_out_rms"):
            self.assertEqual(stats_off[key], stats_on[key])


if __name__ == "__main__":
    unittest.main(verbosity=2)
