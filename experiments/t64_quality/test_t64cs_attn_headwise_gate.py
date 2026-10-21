#!/usr/bin/env python3
"""attn_headwise_gate (T64CSConfig): off = no parameter and byte-identical forward; on = per-head sigmoid scale before o_proj."""

from pathlib import Path
import sys
import unittest

import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid, attention, footprint_report

TINY = dict(vocab_size=256, d_model=64, n_heads=2, n_kv_heads=1, head_dim=32, max_seq_len=64, shared_ffn_hidden=64,
            num_experts=4, expert_ffn_hidden=64, engram_slots=1021, engram_dim=32, n_physical_layers=2, loops=2,
            use_moe=False, use_engram=False)


def build(**kw) -> T64CSHybrid:
    torch.manual_seed(7)
    return T64CSHybrid(T64CSConfig(**TINY, **kw)).eval()


class TestAttnHeadwiseGate(unittest.TestCase):
    def test_off_is_byte_identical_to_default(self):
        a, b = build(), build(attn_headwise_gate=False)
        sa, sb = a.state_dict(), b.state_dict()
        self.assertEqual(list(sa), list(sb))
        self.assertFalse(any("attn_gate" in k for k in sa))
        self.assertTrue(all(torch.equal(sa[k], sb[k]) for k in sa))
        ids = torch.randint(0, 256, (2, 16), generator=torch.Generator().manual_seed(1))
        with torch.no_grad():
            self.assertTrue(torch.equal(a(ids)[0], b(ids)[0]))

    def test_on_adds_one_gate_per_physical_block(self):
        m = build(attn_headwise_gate=True)
        keys = [k for k in m.state_dict() if "attn_gate" in k]
        self.assertEqual(len(keys), len(m.blocks))
        self.assertEqual(tuple(m.blocks[0].attn_gate.weight.shape), (TINY["n_heads"], TINY["d_model"]))

    def test_zero_gate_halves_attention_output(self):
        m = build(attn_headwise_gate=True)
        blk = m.blocks[0]
        with torch.no_grad():
            blk.attn_gate.weight.zero_()
            x = torch.randn(2, 8, TINY["d_model"], generator=torch.Generator().manual_seed(3))
            cos, sin = m.rope(8, x.device)
            ungated, _ = attention(blk.attn, x, cos, sin, False)
            gated, _ = attention(blk.attn, x, cos, sin, False, None, blk.attn_gate)
        torch.testing.assert_close(gated, 0.5 * ungated, rtol=1e-5, atol=1e-6)

    def test_gate_receives_gradient(self):
        m = build(attn_headwise_gate=True).train()
        ids = torch.randint(0, 256, (2, 16), generator=torch.Generator().manual_seed(2))
        logits = m(ids)[0]
        torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, 256), ids[:, 1:].reshape(-1)).backward()
        self.assertTrue(all(b.attn_gate.weight.grad is not None and b.attn_gate.weight.grad.abs().sum() > 0 for b in m.blocks))

    def test_footprint_counts_gate(self):
        off = footprint_report(T64CSConfig(**TINY))
        on = footprint_report(T64CSConfig(**TINY, attn_headwise_gate=True))
        g = T64CSConfig(**TINY).n_physical_layers * TINY["d_model"] * TINY["n_heads"]
        self.assertEqual(on["rdram"]["resident_weights_bytes"] - off["rdram"]["resident_weights_bytes"], 2 * g)
        self.assertEqual(on["compute"]["macs_per_token"] - off["compute"]["macs_per_token"],
                         T64CSConfig(**TINY).n_steps * TINY["d_model"] * TINY["n_heads"])


if __name__ == "__main__":
    unittest.main()
