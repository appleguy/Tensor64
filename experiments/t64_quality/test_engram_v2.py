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

    def test_footprint_report_includes_engram_v2(self):
        from experiments.t64_quality.t64cs_hybrid import footprint_report
        spec = dict(orders=[2, 3], heads=4, d_head=64, rows=[98304, 163840], table_bits=4)
        fp = footprint_report(T64CSConfig(use_moe=False, use_engram=False, core_resident=True, engram_v2=spec))
        self.assertIn("engram_v2", fp)
        self.assertEqual(fp["engram_v2"]["bytes_fetched_per_token"], 8 * 34)
        self.assertEqual(fp["params"]["engram_tables_sd"], fp["engram_v2"]["table_params"])
        self.assertEqual(fp["microsd"]["engram_bytes"], int(fp["engram_v2"]["table_bytes_deployed"]))
        self.assertEqual(fp["microsd"]["reads_per_token"], 8)

    def test_sampler_left_ctx_len_for_4gram_orders(self):
        import json, tempfile
        from pathlib import Path
        import numpy as np
        from experiments.t64_quality.document_masked_sampler_v2 import DocumentMaskedSamplerV2
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            toks = np.arange(10, 50, dtype=np.uint16)
            mask = np.ones_like(toks, dtype=np.uint8)
            (root / "train_general.bin").write_bytes(toks.tobytes())
            (root / "train_general.assistant_mask.bin").write_bytes(mask.tobytes())
            spans = [
                {"start": 0, "end": 20, "all_tokens": 20, "assistant_target_tokens": 20, "sha256": "a" * 64},
                {"start": 20, "end": 40, "all_tokens": 20, "assistant_target_tokens": 20, "sha256": "b" * 64},
            ]
            (root / "train_general.doc_spans.jsonl").write_text("\n".join(json.dumps(s) for s in spans) + "\n")
            s2 = DocumentMaskedSamplerV2(root, "train", 8, {"general": 1.0}, eos_token_id=0, vocab_size=304, seed=7)
            s3 = DocumentMaskedSamplerV2(root, "train", 8, {"general": 1.0}, eos_token_id=0, vocab_size=304, seed=7, left_ctx_len=3)
            x2, y2, l2, _ = s2.batch(16, torch.device("cpu"))
            x3, y3, l3, _ = s3.batch(16, torch.device("cpu"))
            self.assertTrue(torch.equal(x2, x3))
            self.assertTrue(torch.equal(y2, y3))
            self.assertEqual(tuple(l2.shape), (16, 2))
            self.assertEqual(tuple(l3.shape), (16, 3))
            self.assertTrue(torch.equal(l2, l3[:, -2:]))
            # 4-gram chunk continuation with 3 left tokens matches full-sequence hashing
            ids = torch.randint(0, 304, (2, 20))
            full_idx = engram_v2_indices(ids, (2, 3, 4), 2, [101, 211, 307], 304)
            cont_idx = engram_v2_indices(ids[:, 10:], (2, 3, 4), 2, [101, 211, 307], 304, left_ctx=ids[:, 7:10])
            for o in range(3):
                for k in range(2):
                    self.assertTrue(torch.equal(full_idx[o][k][:, 10:], cont_idx[o][k]))

    def test_engram_v3_sweep_jobs_spec_validates(self):
        import json, tempfile
        from pathlib import Path
        from experiments.t64_quality import queue_english_facts_long_wrx80_v2 as q
        spec_path = Path(__file__).resolve().parent / "engram_v3_sweep_jobs_v1.json"
        entries = json.loads(spec_path.read_text(encoding="utf-8"))
        self.assertGreaterEqual(len(entries), 27)
        with tempfile.TemporaryDirectory() as td:
            old_q, old_app = q.Q, q.APPENDED
            q.Q = Path(td)
            state_path = q.Q / "state.json"
            q.APPENDED = q.Q / "appended_jobs.json"
            try:
                q.atomic_write(state_path, q.initial_state())
                res = q.append_jobs(spec_path)
                self.assertEqual(len(res["appended"]), len(entries))
                st = q.inspect_state(state_path)
                self.assertTrue(q.merge_appended(st))
                q.atomic_write(state_path, st)
                st = q.inspect_state(state_path)
                rows = {r["id"]: r for r in st["jobs"]}
                train_entries = [e for e in entries if "arch" in e]
                self.assertEqual(len(train_entries), 9)
                for e in train_entries:
                    jid = e["id"]
                    self.assertIn(jid, rows)
                    self.assertIn(jid + "_factual", rows)
                    self.assertIn(jid + "_ifeval", rows)
                    self.assertLessEqual(e["train"]["steps"], 26700)
                    self.assertEqual(
                        e["train"]["policy_exclusion_sha256"],
                        "0e5034d4eb22bebba6402d86c191d6e85164ba74286132ab3826ff72c586fdac",
                    )
                    cmd = q.command(rows[jid])
                    self.assertIn("--policy-exclusion-sha256", cmd)
                    if "engram_lr_mult" in e["train"]:
                        self.assertIn("--engram-lr-mult", cmd)
            finally:
                q.Q, q.APPENDED = old_q, old_app
                q.EXTRA_ARCH.clear(); q.EXTRA_QAT_BITS.clear(); q.DEPTH_EVAL.clear(); q.SFT_JOBS.clear(); q.VARIANT_EVAL.clear(); q.FACTUAL_EVAL.clear(); q.EXTRA_KEEP_CKPTS.clear(); q.EXTRA_TRAIN.clear()


if __name__ == "__main__":
    unittest.main()

