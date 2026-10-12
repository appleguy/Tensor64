#!/usr/bin/env python3
"""CPU-only prelaunch canaries for matched loop-shared-KV training.

No checkpoint writes, MPS/CUDA allocations, dataset changes, or live evaluation reads.
These tests are correctness gates, not a benchmark or permission to train.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F

from experiments.t64_quality import t64cs_hybrid as model_module
from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid
from experiments.t64_quality.train_t64cs import MixtureSampler, SOURCES


TINY = dict(
    vocab_size=64, d_model=64, n_heads=2, n_kv_heads=1, head_dim=32,
    max_seq_len=32, shared_ffn_hidden=64, n_physical_layers=2, loops=3,
    use_moe=False, use_engram=False, core_resident=True,
)


class SharedKVCanary(unittest.TestCase):
    def make_model(self, share: bool) -> T64CSHybrid:
        torch.manual_seed(1933)
        return T64CSHybrid(T64CSConfig(**TINY, kv_share_loops=share))

    def test_only_kv_semantics_differ_at_initialization(self):
        a = self.make_model(False)
        b = self.make_model(True)
        self.assertEqual(set(a.state_dict()), set(b.state_dict()))
        for name, weight in a.state_dict().items():
            self.assertTrue(torch.equal(weight, b.state_dict()[name]), name)
        self.assertEqual(a.cfg.loops, 3)
        self.assertEqual(b.cfg.loops, 3)
        self.assertFalse(a.cfg.train_loops_min)

    def test_kv_reuse_occurs_exactly_after_loop_zero(self):
        orig = model_module.attention
        for share in (False, True):
            model = self.make_model(share).eval()
            reused = []

            def record(*args, **kwargs):
                reused.append(kwargs.get("kv", args[5] if len(args) > 5 else None) is not None)
                return orig(*args, **kwargs)

            with patch.object(model_module, "attention", side_effect=record):
                with torch.no_grad():
                    model(torch.tensor([[4, 5, 6, 7, 8]]))
            self.assertEqual(reused, [False, False] + ([True, True] * 2 if share else [False] * 4))

    def test_future_suffix_cannot_change_prefix_with_or_without_qat(self):
        x = torch.tensor([[3, 5, 7, 9, 11, 13, 15, 17]])
        alt = x.clone()
        alt[0, 5:] = torch.tensor([20, 21, 22])
        for share in (False, True):
            model = self.make_model(share).eval()
            for qat in (False, True):
                model.enable_qat(qat)
                with torch.no_grad():
                    p, _ = model(x)
                    q, _ = model(alt)
                self.assertTrue(torch.allclose(p[:, :5], q[:, :5], atol=1e-5, rtol=1e-5),
                                f"causality violated share={share} qat={qat}")
                self.assertTrue(torch.isfinite(p).all())

    def test_training_backward_reaches_initial_kv_projections(self):
        x = torch.tensor([[3, 5, 7, 9, 11], [2, 4, 6, 8, 10]])
        for share in (False, True):
            model = self.make_model(share).train()
            for qat in (False, True):
                model.zero_grad(set_to_none=True)
                model.enable_qat(qat)
                logits, aux = model(x)
                (F.cross_entropy(logits[:, :-1].reshape(-1, 64),
                                 x[:, 1:].reshape(-1)) + aux).backward()
                for name in ("k_proj", "v_proj", "q_proj"):
                    grad = getattr(model.blocks[0].attn, name).weight.grad
                    self.assertIsNotNone(grad, f"{name} share={share} qat={qat}")
                    self.assertTrue(torch.isfinite(grad).all())
                    self.assertGreater(float(grad.abs().sum()), 0.0)

    def test_sampler_data_stream_is_independent_of_kv_flag(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for i, (train, val) in enumerate(SOURCES.values()):
                data = (np.arange(1600, dtype=np.uint16) + i * 13) % 64
                data.tofile(root / train)
                data.tofile(root / val)
            persona = root / "frozen_persona.bin"
            p = np.tile(np.array([1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
                                 dtype=np.uint16), 200)
            p.tofile(persona)
            mix = dict(fineweb=.45, tinystories=.20, instruct=.33, persona=.02)
            a = MixtureSampler(root, persona, mix, 8, 1, 1996)
            b = MixtureSampler(root, persona, mix, 8, 1, 1996)
            for _ in range(5):
                for lhs, rhs in zip(a.batch(12, torch.device("cpu")),
                                    b.batch(12, torch.device("cpu"))):
                    self.assertTrue(torch.equal(lhs, rhs))
            self.assertEqual(a.state(), b.state())


if __name__ == "__main__":
    unittest.main()
