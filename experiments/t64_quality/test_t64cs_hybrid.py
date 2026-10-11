#!/usr/bin/env python3
"""Unit tests for the T64-CS Hybrid model and persona eval checkpoint loading."""

from pathlib import Path
import sys
import tempfile
import unittest

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid, footprint_report, ngram_slot_ids
from experiments.t64_quality.eval_persona_quality import load_model_from_checkpoint
from experiments.t64_quality.model import T64Q1Config, T64Q1LMHeadModel

TINY = dict(vocab_size=256, d_model=64, n_heads=2, n_kv_heads=1, head_dim=32, max_seq_len=64, shared_ffn_hidden=64,
            num_experts=4, expert_ffn_hidden=64, engram_slots=1021, engram_dim=32, n_physical_layers=2, loops=2)


def ref_hash(a: int, b: int, c: int, m: int):
    u = lambda v: v & 0xFFFFFFFF
    h2 = u(b * 0x9E3779B1) ^ u(c * 0x85EBCA77)
    h3 = u(a * 0xC2B2AE3D) ^ u(b * 0x27D4EB2F) ^ u(c * 0x165667B1)
    return h2 % m, h3 % m


class TestT64CSHybrid(unittest.TestCase):
    def test_hash_matches_uint32_reference(self):
        ids = torch.tensor([[5, 8191, 0, 77]])
        left = torch.tensor([[8192, 3]])
        s2, s3 = ngram_slot_ids(ids, 524287, 8192, left)
        hist = [8192, 3] + ids[0].tolist()
        for i in range(4):
            self.assertEqual((s2[0, i].item(), s3[0, i].item()), ref_hash(hist[i], hist[i + 1], hist[i + 2], 524287))

    def test_dispatch_matches_naive_loop(self):
        torch.manual_seed(0)
        m = T64CSHybrid(T64CSConfig(**TINY)).eval()
        pool = m.blocks[0].experts
        x = torch.randn(10, 64)
        idx = torch.stack([torch.randperm(4)[:2] for _ in range(10)])
        w = torch.rand(10, 2)
        y, dropped = pool(x, idx, w, capacity=10)
        ref = torch.zeros_like(x)
        for t in range(10):
            for j in range(2):
                e = idx[t, j]
                g, u = (x[t] @ pool.w_gate_up[e]).split(64)
                ref[t] += w[t, j] * ((F.silu(g) * u) @ pool.w_down[e])
        self.assertTrue(torch.allclose(y, ref, atol=1e-5))
        self.assertEqual(float(dropped), 0.0)

    def test_forward_train_eval_qat(self):
        torch.manual_seed(0)
        m = T64CSHybrid(T64CSConfig(**TINY))
        ids = torch.randint(0, 256, (3, 16))
        logits, aux = m(ids, left_ctx=torch.randint(0, 256, (3, 2)))
        self.assertEqual(tuple(logits.shape), (3, 16, 256))
        (F.cross_entropy(logits.reshape(-1, 256), ids.reshape(-1)) + 0.01 * aux).backward()
        self.assertIsNotNone(m.routers[0].weight.grad)
        self.assertIsNotNone(m.engram.bigram.weight.grad)
        m.eval()
        m.enable_qat(True)
        with torch.no_grad():
            logits_q, _ = m(ids)
        self.assertEqual(m.last_stats["expert_drop_frac"], 0.0)
        self.assertTrue(torch.isfinite(logits_q).all())

    def test_default_footprint_fits_hardware_budget(self):
        fp = footprint_report(T64CSConfig())
        self.assertTrue(fp["pi_stream"]["slab_ge_16KiB"])
        self.assertLess(fp["cart_sdram_bytes"], 64 * 1024 * 1024)
        self.assertLess(fp["pi_stream"]["bytes_per_token"], 9.33e6)  # 1.5 tok/s at 13.99 MB/s
        self.assertEqual(fp["microsd"]["slot_bytes"], 512)

    def test_streamed_dense_baseline_is_bus_matched(self):
        cfg = T64CSConfig(loops=1, n_physical_layers=5, use_moe=False, use_engram=False, shared_ffn_hidden=1408, core_resident=False)
        fp = footprint_report(cfg)
        self.assertAlmostEqual(fp["pi_stream"]["bytes_per_token"] / 1e6, 9.2, delta=0.1)
        self.assertEqual(fp["rdram"]["resident_weights_bytes"] < 100_000, True)


class TestEvalCheckpointLoading(unittest.TestCase):
    def test_legacy_model_key_loads_strictly(self):
        cfg = T64Q1Config(vocab_size=256, d_model=64, n_layers=2, n_heads=2, n_kv_heads=1, head_dim=32, ffn_hidden=128, max_seq_len=64)
        src = T64Q1LMHeadModel(cfg)
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "ck.pt"
            torch.save({"step": 1, "model": src.state_dict(), "config": cfg}, p)
            m, _ = load_model_from_checkpoint(p, torch.device("cpu"), 256)
            self.assertTrue(torch.equal(m.embedding.weight, src.embedding.weight))
            torch.save({"step": 1, "weights": src.state_dict()}, p)
            with self.assertRaises(KeyError):
                load_model_from_checkpoint(p, torch.device("cpu"), 256)

    def test_hybrid_checkpoint_roundtrip(self):
        src = T64CSHybrid(T64CSConfig(**TINY))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "h.pt"
            torch.save({"arch": "t64cs_hybrid", "arch_config": TINY, "model_state_dict": src.state_dict(), "qat_enabled": True}, p)
            m, meta = load_model_from_checkpoint(p, torch.device("cpu"), 256)
            self.assertTrue(meta["qat_enabled"])
            self.assertTrue(torch.equal(m.engram.trigram.weight, src.engram.trigram.weight))


if __name__ == "__main__":
    unittest.main()
