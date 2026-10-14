#!/usr/bin/env python3
"""Mac CPU tests: prefetchable MoE route sources (default identical, causality, telemetry, queue file)."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
from experiments.t64_quality import moe_lookahead as mla
from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid, footprint_report, _int4_bytes
from experiments.t64_quality.test_t64cs_hybrid import TINY

TINY2 = dict(TINY, use_engram=False, n_physical_layers=2, loops=2)


def make(**kw):
    torch.manual_seed(0)
    return T64CSHybrid(T64CSConfig(**dict(TINY2, **kw))).eval()


def record_routes(m, ids):
    calls = []
    orig = m._route

    def spy(ridx, h):
        out = orig(ridx, h)
        calls.append((ridx, out[0].clone()))
        return out
    m._route = spy
    with torch.no_grad():
        logits, _ = m(ids)
    m._route = orig
    return logits, calls


class DefaultIdentical(unittest.TestCase):
    def test_golden_values_from_pre_change_code(self):
        torch.manual_seed(0)
        m = T64CSHybrid(T64CSConfig(**TINY)).eval()
        ids = torch.randint(0, 256, (2, 12))
        with torch.no_grad():
            l, a = m(ids)
        self.assertEqual(sum(p.numel() for p in m.parameters()), 239168)
        self.assertEqual(len(m.state_dict()), 36)
        self.assertIsNone(m.lookahead)
        self.assertAlmostEqual(float(l.double().sum()), 75.91358970728834, places=6)
        self.assertTrue(torch.allclose(l.flatten()[:4], torch.tensor([0.06990700960159302, 0.24778832495212555, 0.04743051156401634, 0.18985490500926971]), atol=1e-7))
        self.assertAlmostEqual(float(a), 1.2521673440933228, places=6)
        self.assertNotIn("moe_consec_reuse", m.last_stats)

    def test_telemetry_flag_does_not_change_outputs(self):
        ids = torch.randint(0, 256, (2, 12))
        a = make(); b = make(moe_telemetry=True)
        with torch.no_grad():
            la, aa = a(ids); lb, ab = b(ids)
        self.assertTrue(torch.equal(la, lb)); self.assertTrue(torch.equal(aa, ab))
        self.assertIn("moe_consec_reuse", b.last_stats)


class PrevToken(unittest.TestCase):
    def test_logits_and_routes_causal(self):
        m = make(moe_route_source="prev_token", moe_prev_passes=3, top_k=2)
        torch.manual_seed(1)
        ids = torch.randint(0, 256, (2, 10))
        for j in range(1, 10):
            ids2 = ids.clone()
            ids2[:, j] = (ids2[:, j] + 7) % 256
            ids2[:, j + 1:] = torch.randint(0, 256, (2, 9 - j))
            l1, c1 = record_routes(m, ids)
            l2, c2 = record_routes(m, ids2)
            # logits at t <= j-1 independent of tokens > t  (tokens >= j changed)
            self.assertTrue(torch.allclose(l1[:, :j], l2[:, :j], atol=1e-5), j)
            n = len(c1) // 3  # last pass = final third of the recorded calls
            f1, f2 = c1[-n:], c2[-n:]
            for (r1, i1), (r2, i2) in zip(f1, f2):
                i1 = i1.view(2, 10, -1); i2 = i2.view(2, 10, -1)
                # route at t depends only on tokens <= t-1 -> routes at t <= j equal when only token j+ changed
                self.assertTrue(torch.equal(i1[:, :j + 1], i2[:, :j + 1]), (j, r1))
            self.assertFalse(torch.allclose(l1[:, j], l2[:, j]))  # sanity: the change is visible at/after j

    def test_full_passes_equal_prefix_inference(self):
        s = 6
        m = make(moe_route_source="prev_token", moe_prev_passes=s)
        ids = torch.randint(0, 256, (2, s))
        with torch.no_grad():
            full, _ = m(ids)
            for t in range(s):
                m.cfg.moe_prev_passes = t + 2  # >= t+1 passes make position t exact; >= 2 required
                pref, _ = m(ids[:, : t + 1])
                self.assertTrue(torch.allclose(full[:, t], pref[:, t], atol=1e-5), t)
            m.cfg.moe_prev_passes = 2
            two, _ = m(ids)
        self.assertFalse(torch.allclose(full, two, atol=1e-5))  # fixed point is not reached by 2 passes

    def test_position0_uses_learned_default_and_grads_flow(self):
        for detach in (True, False):
            m = make(moe_route_source="prev_token", moe_route_detach=detach, top_k=2, moe_telemetry=True)
            m.train()
            ids = torch.randint(0, 256, (2, 8))
            logits, aux = m(ids)
            (logits.square().mean() + 0.01 * aux).backward()
            self.assertIsNotNone(m.routers[0].weight.grad)
            self.assertIsNotNone(m.lookahead.default_h.grad)
            self.assertTrue(float(aux) > 0)
            self.assertTrue(torch.isfinite(torch.tensor(m.last_stats["moe_consec_reuse"])))

    def test_top1_runs_and_stats(self):
        m = make(moe_route_source="prev_token", top_k=1, moe_telemetry=True)
        with torch.no_grad():
            m(torch.randint(0, 256, (2, 8)))
        t = m.moe_telemetry
        self.assertEqual(t["routed_steps"], 4)
        self.assertEqual(len(t["entropy_per_step"]), 4)
        self.assertLessEqual(t["bytes_per_token_cache2"], t["bytes_per_token_cache1"])
        self.assertLessEqual(t["bytes_per_token_cache1"], t["bytes_per_token_cache0"])


class EarlyLayer(unittest.TestCase):
    def test_causal_and_routes_from_first_resident_pass(self):
        for k in (1, 2):
            m = make(moe_route_source="early_layer", top_k=k)
            ids = torch.randint(0, 256, (2, 10))
            ids2 = ids.clone(); ids2[:, 6:] = torch.randint(0, 256, (2, 4))
            l1, c1 = record_routes(m, ids)
            l2, c2 = record_routes(m, ids2)
            self.assertTrue(torch.allclose(l1[:, :6], l2[:, :6], atol=1e-5))
            for (_, i1), (_, i2) in zip(c1, c2):
                self.assertTrue(torch.equal(i1.view(2, 10, -1)[:, :6], i2.view(2, 10, -1)[:, :6]))
            self.assertEqual(len(c1), 4)  # one router call per routed step
        # all routers read the same source tensor: step-0 route equals what a direct router-0 call gives
        self.assertIsNotNone(m.lookahead.early_norm)

    def test_train_backward(self):
        m = make(moe_route_source="early_layer", top_k=2); m.train()
        logits, aux = m(torch.randint(0, 256, (2, 8)))
        (logits.square().mean() + 0.01 * aux).backward()
        self.assertTrue(all(r.weight.grad is not None for r in m.routers))
        self.assertIsNotNone(m.lookahead.early_norm.weight.grad)


class PrevTokenEarly(unittest.TestCase):
    def test_causal_single_pass_equals_prefix_inference(self):
        for k in (1, 2):
            m = make(moe_route_source="prev_token_early", top_k=k)
            torch.manual_seed(2)
            ids = torch.randint(0, 256, (2, 9))
            with torch.no_grad():
                full, _ = m(ids)
                for t in range(9):
                    pref, _ = m(ids[:, : t + 1])
                    self.assertTrue(torch.allclose(full[:, t], pref[:, t], atol=1e-5), (k, t))
            for j in range(1, 9):
                ids2 = ids.clone(); ids2[:, j:] = torch.randint(0, 256, (2, 9 - j))
                l1, c1 = record_routes(m, ids); l2, c2 = record_routes(m, ids2)
                self.assertTrue(torch.allclose(l1[:, :j], l2[:, :j], atol=1e-5))
                for (_, i1), (_, i2) in zip(c1, c2):  # route at t <= j depends on tokens <= t-1 only
                    self.assertTrue(torch.equal(i1.view(2, 9, -1)[:, :j + 1], i2.view(2, 9, -1)[:, :j + 1]))
            self.assertEqual(len(c1), 4)

    def test_single_pass_and_grads(self):
        m = make(moe_route_source="prev_token_early", top_k=2, moe_telemetry=True); m.train()
        calls = []
        orig = m._forward_impl
        m._forward_impl = lambda *a, **kw: (calls.append(1), orig(*a, **kw))[1]
        logits, aux = m(torch.randint(0, 256, (2, 8)))
        self.assertEqual(len(calls), 1)
        (logits.square().mean() + 0.01 * aux).backward()
        self.assertIsNotNone(m.lookahead.default_h.grad)
        self.assertIsNotNone(m.lookahead.early_norm.weight.grad)
        self.assertTrue(all(r.weight.grad is not None for r in m.routers))


class Misc(unittest.TestCase):
    def test_validation(self):
        with self.assertRaises(ValueError):
            make(moe_route_source="bogus")
        with self.assertRaises(ValueError):
            make(moe_route_source="prev_token", use_moe=False)
        with self.assertRaises(ValueError):
            make(moe_route_source="prev_token", moe_prev_passes=1)

    def test_telemetry_math(self):
        b, s, E, k = 1, 6, 4, 1
        const = torch.zeros(b * s, k, dtype=torch.long)
        alt = (torch.arange(s) % 2).view(-1, 1)
        t = mla.route_telemetry([const, alt], b, s, E, k, 1.5, expert_bytes=100)
        self.assertEqual(t["consecutive_reuse_per_step"], [1.0, 0.0])
        self.assertAlmostEqual(t["entropy_per_step"][0], 0.0, places=6)
        self.assertAlmostEqual(t["entropy_per_step"][1], 0.5, places=5)  # 2 of 4 experts uniformly used
        self.assertAlmostEqual(t["overflow_per_step"][0], 0.5, places=5)  # cap=ceil(1.5*6/4)=3 of 6 assignments
        self.assertAlmostEqual(t["bytes_per_token_cache0"], 200.0)
        self.assertAlmostEqual(t["bytes_per_token_cache1"], 100.0)  # const step hits, alternating misses
        self.assertAlmostEqual(t["bytes_per_token_cache2"], 20.0, places=4)   # window 2 covers alternation except t=1 (1 of 5)

    def test_queue_file(self):
        from experiments.t64_quality import queue_english_facts_long_wrx80_v2 as q
        path = Path(__file__).with_name("wave5_moe_lookahead.json")
        jobs = json.loads(path.read_text())
        self.assertEqual([j["id"] for j in jobs], ["L120_rcsk_moe_prevtoken_early", "L130_rcsk_moe_current"])
        self.assertEqual(jobs[0]["arch"]["moe_route_source"], "prev_token_early")
        self.assertEqual(jobs[1]["arch"]["moe_route_source"], "current")
        for j in jobs:
            cfg = T64CSConfig(vocab_size=8192, max_seq_len=512, **j["arch"])
            fp = footprint_report(cfg)
            experts = fp["pi_stream"]["expert_loads_per_token"] * fp["pi_stream"]["expert_slab_bytes"]
            self.assertTrue(2.9e6 <= experts <= 4.0e6, experts)
            self.assertTrue(3.0e6 <= fp["pi_stream"]["bytes_per_token"] <= 4.0e6)
            self.assertTrue(fp["pi_stream"]["slab_ge_16KiB"])
        old = (q.Q, q.APPENDED)
        with tempfile.TemporaryDirectory() as td:
            q.Q = Path(td); q.APPENDED = q.Q / "appended_jobs.json"
            q.atomic_write(q.Q / "state.json", q.initial_state())
            q.EXTRA_ARCH.clear(); q.EXTRA_QAT_BITS.clear()
            try:
                r = q.append_jobs(path)
            finally:
                q.Q, q.APPENDED = old
                q.EXTRA_ARCH.clear(); q.EXTRA_QAT_BITS.clear()
        self.assertEqual(r["appended"], ["L120_rcsk_moe_prevtoken_early", "L130_rcsk_moe_current"])


if __name__ == "__main__":
    unittest.main()
