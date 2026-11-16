import unittest

import torch
import torch.nn as nn
import torch.nn.functional as F

from codesign.numerics_v1.shared_qat import kv_quantize, linear_ste_from_weight
from codesign.numerics_v1.shared_qat_integration import shared_c_qat
from experiments.t64_quality.t64cs_hybrid import SwiGLU, attention, T64CSConfig, StreamedExpertPool
from experiments.t64_quality.model import T64Q1Attention, apply_rotary_pos_emb


class IntegrationTest(unittest.TestCase):
    def test_ffn_forward_backward_and_restore(self):
        torch.manual_seed(1)
        f = SwiGLU(16, 16)
        x = torch.randn(2, 16, requires_grad=True)
        original = f.forward.__func__
        with shared_c_qat(f):
            actual = f(x, qat=True)
            expected = linear_ste_from_weight(F.silu(linear_ste_from_weight(x, f.gate_proj.weight)) * linear_ste_from_weight(x, f.up_proj.weight), f.down_proj.weight)
            self.assertTrue(torch.equal(actual, expected))
            actual.sum().backward()
            self.assertTrue(torch.isfinite(x.grad).all())
            self.assertIsNotNone(f.gate_proj.weight.grad)
            with self.assertRaises(ValueError):
                with shared_c_qat(f):
                    pass
        self.assertIs(f.forward.__func__, original)

    def test_attention_per_token_kv_and_restore_on_error(self):
        torch.manual_seed(2)
        cfg = T64CSConfig(d_model=32, n_heads=4, n_kv_heads=2, head_dim=8)
        attn = T64Q1Attention(cfg.attention_config())
        x = torch.randn(2, 3, 32, requires_grad=True)
        cos, sin = torch.ones(3, 8), torch.zeros(3, 8)
        with self.assertRaisesRegex(RuntimeError, 'abort'):
            with shared_c_qat(attn):
                out, (k, v) = attention(attn, x, cos, sin, True)
                rawk = linear_ste_from_weight(x, attn.k_proj.weight).view(2, 3, 2, 8).transpose(1, 2)
                rawv = linear_ste_from_weight(x, attn.v_proj.weight).view(2, 3, 2, 8).transpose(1, 2)
                _, rawk = apply_rotary_pos_emb(rawk, rawk, cos, sin)
                for got, raw in ((k, rawk), (v, rawv)):
                    codes, scales = kv_quantize(raw.reshape(-1, 8).detach())
                    self.assertTrue(torch.equal(got.detach(), (codes.float() * scales[:, None]).reshape_as(raw)))
                out.sum().backward()
                self.assertTrue(torch.isfinite(x.grad).all())
                raise RuntimeError('abort')
        self.assertNotIn('_opt_attention', attn.__dict__)

    def test_g3_engram_epilogue_hook(self):
        from experiments.t64_quality.engram_v2 import EngramV2
        from experiments.t64_quality.qat_scales import set_qat_scale
        en = EngramV2(512, 64, dict(orders=[2, 3], heads=1, d_head=32, rows=[17, 19], table_bits=4))
        nn.init.normal_(en.v_proj.weight, std=0.02)
        set_qat_scale(en, 'q15'); en.eval(); en.collect_stats = False
        x = torch.randn(1, 2, 512, requires_grad=True); ids = torch.tensor([[2, 3]])
        with shared_c_qat(en, g3_ops=True, g3_engram_epilogue=True):
            self.assertIn('_shared_c_engram_epilogue', en.__dict__)
            out, gate = en(x, ids, qat=True)
            (out.sum() + gate).backward()
            self.assertTrue(torch.isfinite(x.grad).all())
            self.assertTrue(torch.isfinite(en.h_norm.weight.grad).all())
        self.assertNotIn('_shared_c_engram_epilogue', en.__dict__)

    def test_g3_engram_epilogue_hook_d640(self):
        from experiments.t64_quality.engram_v2 import EngramV2
        from experiments.t64_quality.qat_scales import set_qat_scale
        en = EngramV2(640, 64, dict(orders=[2, 3], heads=1, d_head=32, rows=[17, 19], table_bits=4))
        nn.init.normal_(en.v_proj.weight, std=0.02)
        set_qat_scale(en, 'q15'); en.eval(); en.collect_stats = False
        x = torch.randn(1, 2, 640, requires_grad=True); ids = torch.tensor([[2, 3]])
        with shared_c_qat(en, g3_ops=True, g3_engram_epilogue=True):
            self.assertIn('_shared_c_engram_epilogue', en.__dict__)
            out, gate = en(x, ids, qat=True)
            (out.sum() + gate).backward()
            self.assertTrue(torch.isfinite(x.grad).all())
            self.assertTrue(torch.isfinite(en.h_norm.weight.grad).all())
        self.assertNotIn('_shared_c_engram_epilogue', en.__dict__)

    def test_g3_engram_projection_hook(self):
        from experiments.t64_quality.engram_v2 import EngramV2
        from experiments.t64_quality.qat_scales import set_qat_scale
        from unittest.mock import patch
        torch.manual_seed(11)
        en = EngramV2(64, 64, dict(orders=[2, 3], heads=1, d_head=32, rows=[17, 19], table_bits=4))
        nn.init.normal_(en.v_proj.weight, std=0.02)
        set_qat_scale(en, 'q15'); en.eval(); en.collect_stats = False
        x = torch.randn(1, 2, 64, requires_grad=True); ids = torch.tensor([[2, 3]])
        with patch('codesign.numerics_v1.shared_qat_integration.linear_ste_from_weight', wraps=linear_ste_from_weight) as linear:
            with shared_c_qat(en, g3_ops=True):
                out, _ = en(x, ids, qat=True)
                self.assertEqual(linear.call_count, 2)
                with self.assertRaisesRegex(ValueError, 'requires QAT'):
                    en(x, ids, qat=False)
                out.sum().backward()
                self.assertTrue(torch.isfinite(en.k_proj.weight.grad).all())
                self.assertTrue(torch.isfinite(en.v_proj.weight.grad).all())
        self.assertNotIn('_shared_c_engram_linear', en.__dict__)

    def test_g3_router_hook_and_restore(self):
        from experiments.t64_quality.t64cs_hybrid import build_model
        from experiments.t64_quality.runtime_qat import runtime_router_reference
        m = build_model(dict(vocab_size=64, d_model=64, n_heads=4, n_kv_heads=2,
                             head_dim=16, max_seq_len=4, n_physical_layers=1, loops=1,
                             shared_ffn_hidden=64, expert_ffn_hidden=64, num_experts=4,
                             top_k=1, use_moe=True, use_engram=False, moe_top1_raw_gate=True))
        x = torch.randn(2, 64, requires_grad=True)
        with shared_c_qat(m, g3_router=True):
            idx, w, *_ = m._route(0, x, collect_stats=False)
            _, probs = runtime_router_reference(x, m.routers[0].weight)
            torch.testing.assert_close(w, probs.gather(1, idx), rtol=0, atol=0)
            w.sum().backward()
            self.assertTrue(torch.isfinite(x.grad).all())
        self.assertNotIn('_shared_c_router', m.__dict__)

    def test_g3_low_rank_head_context(self):
        from experiments.t64_quality.t64cs_hybrid import build_model
        torch.manual_seed(10)
        m = build_model(dict(vocab_size=64, d_model=64, n_heads=4, n_kv_heads=2,
                             head_dim=16, max_seq_len=4, n_physical_layers=1,
                             loops=1, n_groups=1, shared_ffn_hidden=64,
                             use_moe=False, use_engram=False, head_rank=64))
        m.enable_qat(True); m.set_qat_scale('q15'); m.eval()
        tokens = torch.tensor([[2, 3]])
        with shared_c_qat(m, g3_head=True):
            hidden, _, _ = m(tokens, return_head_features=True)
            expected = linear_ste_from_weight(linear_ste_from_weight(hidden, m.head_a.T), m.head_b.T)
            actual, _ = m(tokens)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            actual.sum().backward()
            self.assertTrue(torch.isfinite(m.head_a.grad).all())
            self.assertTrue(torch.isfinite(m.head_b.grad).all())
        self.assertNotIn('_shared_c_head_linear', m.__dict__)

    def test_g3_ops_norm_ffn_and_expert_restore(self):
        from experiments.t64_quality.model import RMSNorm
        from experiments.t64_quality.runtime_qat import runtime_rmsnorm_reference, runtime_swiglu_reference
        torch.manual_seed(9)
        norm, ffn, pool = RMSNorm(64), SwiGLU(64, 64), StreamedExpertPool(64, 64, 1)
        nn.init.normal_(pool.w_gate_up, std=0.1)
        nn.init.normal_(pool.w_down, std=0.1)
        model = nn.ModuleList([norm, ffn, pool])
        x = torch.randn(2, 64, requires_grad=True)
        with shared_c_qat(model, g3_ops=True):
            torch.testing.assert_close(norm(x), runtime_rmsnorm_reference(x, norm.weight), rtol=0, atol=0)
            gate = linear_ste_from_weight(x, ffn.gate_proj.weight)
            up = linear_ste_from_weight(x, ffn.up_proj.weight)
            expected = linear_ste_from_weight(runtime_swiglu_reference(gate, up), ffn.down_proj.weight)
            torch.testing.assert_close(ffn(x, qat=True), expected, rtol=0, atol=0)
            out, _ = pool(x, torch.zeros(2, 1, dtype=torch.long), torch.ones(2, 1), 2, qat=True)
            gu = linear_ste_from_weight(x, pool.w_gate_up[0].T)
            g, u = gu.chunk(2, -1)
            torch.testing.assert_close(out, linear_ste_from_weight(runtime_swiglu_reference(g, u), pool.w_down[0].T), rtol=0, atol=0)
            (norm(x).sum() + ffn(x, qat=True).sum() + out.sum()).backward()
            self.assertTrue(torch.isfinite(x.grad).all())
        self.assertNotIn('_shared_c_swiglu', pool.__dict__)
        self.assertNotIn('_shared_c_expert_linear', pool.__dict__)
        self.assertNotIn('forward', norm.__dict__)
        with self.assertRaisesRegex(ValueError, 'eps'):
            with shared_c_qat(RMSNorm(64, eps=1e-5), g3_ops=True):
                pass

    def test_g3_attention_reference_opt_in_and_reuse(self):
        from experiments.t64_quality.runtime_qat import runtime_attention_block_reference
        torch.manual_seed(7)
        cfg = T64CSConfig(d_model=512, n_heads=8, n_kv_heads=2, head_dim=64)
        attn = T64Q1Attention(cfg.attention_config())
        x = torch.randn(1, 2, 512, requires_grad=True)
        cos, sin = torch.ones(2, 64), torch.zeros(2, 64)
        with shared_c_qat(attn, g3_attention=True):
            out, kv = attention(attn, x, cos, sin, True)
            expected = runtime_attention_block_reference(attn, x, cos, sin)
            torch.testing.assert_close(out, expected, rtol=0, atol=0)
            reused, _ = attention(attn, x, cos, sin, True, kv=kv)
            torch.testing.assert_close(out, reused, rtol=0, atol=0)
            out.sum().backward()
            self.assertTrue(torch.isfinite(x.grad).all())
        self.assertNotIn('_opt_attention', attn.__dict__)

    def test_kv_reuse_and_reject_existing_optimization(self):
        torch.manual_seed(3)
        cfg = T64CSConfig(d_model=32, n_heads=4, n_kv_heads=2, head_dim=8)
        attn = T64Q1Attention(cfg.attention_config())
        x = torch.randn(1, 2, 32, requires_grad=True)
        cos, sin = torch.ones(2, 8), torch.zeros(2, 8)
        with shared_c_qat(attn):
            out, kv = attention(attn, x, cos, sin, True)
            reused, same_kv = attention(attn, x, cos, sin, True, kv=kv)
            self.assertTrue(torch.equal(out, reused))
            self.assertIs(same_kv[0], kv[0])
            self.assertIs(same_kv[1], kv[1])
            with self.assertRaises(ValueError):
                attention(attn, x, cos, sin, False)
        existing = lambda *args: None
        attn._opt_attention = existing
        with self.assertRaises(ValueError):
            with shared_c_qat(attn):
                pass
        self.assertIs(attn._opt_attention, existing)

    def test_static_expert_optimization_does_not_leak(self):
        # Nested contexts with a preexisting instance forward must restore it.
        f = SwiGLU(16, 16)
        saved = lambda x, qat=False: x
        f.forward = saved
        with shared_c_qat(f):
            self.assertIsNot(f.forward, saved)
        self.assertIs(f.forward, saved)

    def test_expert_dispatch_and_gradients(self):
        torch.manual_seed(4)
        pool = StreamedExpertPool(16, 16, 2)
        nn.init.normal_(pool.w_gate_up, std=0.1)
        nn.init.normal_(pool.w_down, std=0.1)
        x = torch.randn(2, 16, requires_grad=True)
        idx = torch.tensor([[0], [1]])
        weights = torch.ones(2, 1)
        with shared_c_qat(pool):
            out, dropped = pool(x, idx, weights, capacity=1, qat=True)
            expected = []
            for i in range(2):
                gu = linear_ste_from_weight(x[i], pool.w_gate_up[i].T)
                g, u = gu.split(16)
                expected.append(linear_ste_from_weight(F.silu(g) * u, pool.w_down[i].T))
            self.assertTrue(torch.equal(out, torch.stack(expected)))
            self.assertEqual(dropped.item(), 0)
            out.sum().backward()
            self.assertTrue(torch.isfinite(x.grad).all())
            self.assertIsNotNone(pool.w_gate_up.grad)
            self.assertIsNotNone(pool.w_down.grad)
        self.assertNotIn('_shared_c_expert_linear', pool.__dict__)

    def test_expert_static_matches_legacy_with_padding_and_overflow(self):
        torch.manual_seed(5)
        pool = StreamedExpertPool(16, 16, 2)
        nn.init.normal_(pool.w_gate_up, std=0.1)
        nn.init.normal_(pool.w_down, std=0.1)
        x = torch.randn(4, 16, requires_grad=True)
        idx = torch.tensor([[0], [0], [1], [1]])
        valid = torch.tensor([True, True, False, True])
        weights = torch.tensor([[0.7], [0.5], [0.8], [0.4]])
        with shared_c_qat(pool):
            pool.dispatch_mode = 'legacy'
            expected, dropped = pool(x, idx, weights, 1, qat=True, valid=valid)
            pool.dispatch_mode = 'static'
            actual, static_dropped = pool(x, idx, weights, 1, qat=True, valid=valid)
            self.assertTrue(torch.equal(actual, expected))
            self.assertTrue(torch.equal(dropped, static_dropped))
            self.assertTrue(torch.equal(actual[1:3], torch.zeros_like(actual[1:3])))
            actual.sum().backward()
            self.assertTrue(torch.isfinite(x.grad).all())
            with self.assertRaises(ValueError):
                pool(x, idx, weights, 1, qat=False, valid=valid)

    def test_expert_existing_hook_preserved(self):
        pool = StreamedExpertPool(16, 16, 2)
        hook = lambda *args: None
        pool._shared_c_expert_linear = hook
        with self.assertRaises(ValueError):
            with shared_c_qat(pool):
                pass
        self.assertIs(pool._shared_c_expert_linear, hook)

    def test_preflight_rejects_unsupported_parameters_without_mutation(self):
        f = SwiGLU(16, 16).to(dtype=torch.float64)
        original = f.forward.__func__
        with self.assertRaisesRegex(ValueError, 'CPU float32'):
            with shared_c_qat(f):
                pass
        self.assertIs(f.forward.__func__, original)
        self.assertNotIn('_shared_c_qat_active', f.__dict__)


if __name__ == '__main__':
    unittest.main()
