"""Mac CPU tests for Engram v2: default byte-identical, zero-init identity, hashing determinism, QAT, telemetry."""
import unittest
import torch

from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid
from experiments.t64_quality.engram_v2 import (EngramV2, engram_v2_indices, byte_report, next_prime,
                                               fake_quant_rows)

BASE = dict(vocab_size=304, d_model=64, n_heads=4, n_kv_heads=2, head_dim=16, n_physical_layers=2, loops=2,
            shared_ffn_hidden=64, use_moe=False, use_engram=False, core_resident=True, kv_share_loops=True)
SPEC = dict(orders=[2, 3], heads=2, d_head=32, rows=[101, 211], table_bits=8)


def _model(**kw):
    torch.manual_seed(0)
    return T64CSHybrid(T64CSConfig(**BASE, **kw)).eval()


GOLDEN = [38, 52, 131, 50]


class T(unittest.TestCase):
    def test_default_state_dict_and_logits_unchanged(self):
        m = _model()
        self.assertIsNone(m.cfg.engram_v2)
        self.assertFalse(any("engram" in k for k in m.state_dict()))
        x = torch.randint(0, 304, (2, 12))
        with torch.no_grad():
            a, _ = m(x)
        torch.manual_seed(0)
        m2 = T64CSHybrid(T64CSConfig(**BASE)).eval()
        with torch.no_grad():
            b, _ = m2(x)
        self.assertTrue(torch.equal(a, b))
        self.assertNotIn("engram_gate_mean", m.last_stats)

    def test_zero_init_identity_logits(self):
        base = _model()
        eng = _model(engram_v2=SPEC)
        eng.load_state_dict(base.state_dict(), strict=False)
        x = torch.randint(0, 304, (2, 12))
        with torch.no_grad():
            a, _ = base(x)
            b, _ = eng(x)
            c, _ = eng(x)
        self.assertTrue(torch.equal(a, b))
        self.assertTrue(torch.equal(b, c))

    def test_nonzero_after_v_changes_and_qat(self):
        eng = _model(engram_v2=SPEC)
        torch.nn.init.normal_(eng.engram.v_proj.weight, std=0.1)
        base = _model()
        base.load_state_dict({k: v for k, v in eng.state_dict().items() if "engram" not in k})
        x = torch.randint(0, 304, (2, 12))
        with torch.no_grad():
            self.assertFalse(torch.allclose(eng(x)[0], base(x)[0]))
        eng.enable_qat(True)
        with torch.no_grad():
            eng(x)

    def test_gradients_reach_tables_only_after_v_nonzero(self):
        eng = _model(engram_v2=SPEC).train()
        x = torch.randint(0, 304, (2, 12))
        eng(x)[0].sum().backward()
        g0 = eng.engram.tables[0].grad
        self.assertTrue(g0 is None or g0.abs().sum().item() == 0)
        self.assertGreater(eng.engram.v_proj.weight.grad.abs().sum().item(), 0)
        torch.nn.init.normal_(eng.engram.v_proj.weight, std=0.1)
        eng.zero_grad()
        eng(x)[0].sum().backward()
        self.assertGreater(eng.engram.tables[0].grad.abs().sum().item(), 0)

    def test_hash_determinism_range_and_causality(self):
        ids = torch.randint(0, 304, (2, 20))
        a = engram_v2_indices(ids, (2, 3), 2, [101, 211], 304)
        b = engram_v2_indices(ids.clone(), (2, 3), 2, [101, 211], 304)
        for o in range(2):
            for k in range(2):
                self.assertTrue(torch.equal(a[o][k], b[o][k]))
                self.assertTrue(int(a[o][k].max()) < [101, 211][o] and int(a[o][k].min()) >= 0)
        # heads differ
        self.assertFalse(torch.equal(a[0][0], a[0][1]))
        # causal: changing a future token does not change earlier rows
        ids2 = ids.clone(); ids2[:, 10:] = (ids2[:, 10:] + 1) % 304
        c = engram_v2_indices(ids2, (2, 3), 2, [101, 211], 304)
        self.assertTrue(torch.equal(a[1][1][:, :10], c[1][1][:, :10]))
        # chunk continuation with left_ctx equals full-sequence hashing
        d = engram_v2_indices(ids[:, 10:], (2, 3), 2, [101, 211], 304, left_ctx=ids[:, 8:10])
        self.assertTrue(torch.equal(a[1][1][:, 10:], d[1][1]))
        self.assertTrue(torch.equal(a[0][1][:, 10:], d[0][1]))
        # pinned golden values guard against accidental hash change
        g = engram_v2_indices(torch.tensor([[1, 2, 3, 4]]), (2, 3), 2, [101, 211], 304)
        self.assertEqual([int(g[o][k][0, 3]) for o in range(2) for k in range(2)], GOLDEN)

    def test_telemetry_and_bytes(self):
        eng = _model(engram_v2=SPEC).train()
        eng(torch.randint(0, 304, (4, 32)))
        s = eng.last_stats
        for k in ("engram_v2_gate_mean", "engram_v2_touched_frac", "engram_v2_collision_all_heads_o3",
                  "engram_v2_gate_hist0"):
            self.assertIn(k, s)
        self.assertAlmostEqual(sum(s[f"engram_v2_gate_hist{i}"] for i in range(8)), 1.0, places=4)
        r = byte_report(dict(orders=[2, 3], heads=4, d_head=64, table_bits=8, rows=[98304, 163840]))
        self.assertEqual(r["bytes_fetched_per_token"], 8 * 66)
        self.assertEqual(r["d_mem"], 512)
        self.assertTrue(next_prime(98304) == 98317)

    def test_fake_quant_rows_levels(self):
        w = torch.randn(5, 64)
        q = fake_quant_rows(w, 4)
        for r in range(5):
            self.assertLessEqual(len(torch.unique(q[r])), 16)



if __name__ == "__main__":
    unittest.main()
