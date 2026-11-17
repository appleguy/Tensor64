"""Unit and numerical parity tests (CPU + MPS) for kernel_optimizations.py (Increment 2)."""

from __future__ import annotations

import copy
import unittest
import torch
import torch.nn.functional as F

from experiments.t64_quality.model import (
    fake_quantize_tile_int4,
    apply_rotary_pos_emb,
)
from experiments.t64_quality.t64cs_hybrid import (
    T64CSConfig,
    T64CSHybrid,
    _fq_stacked,
)
from experiments.t64_quality import moe_lookahead as mla
from experiments.t64_quality import kernel_optimizations as kopt


def _test_devices():
    devs = [torch.device("cpu")]
    if torch.backends.mps.is_available():
        devs.append(torch.device("mps"))
    return devs


def _tiny_a2_cfg(**overrides) -> T64CSConfig:
    base = dict(
        vocab_size=256,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        head_dim=16,
        max_seq_len=64,
        n_groups=2,
        loops=2,
        loops_per_group=(2, 2),
        n_physical_layers=2,
        shared_ffn_hidden=128,
        use_moe=True,
        num_experts=6,
        expert_ffn_hidden=128,
        top_k=1,
        capacity_factor=2.0,
        route_mode="per_layer",
        moe_route_source="prev_token_early",
        moe_telemetry=True,
        moe_top1_raw_gate=True,
        kv_share_loops=True,
        core_resident=False,
        use_engram=False,
        engram_after_step=0,
        engram_v2={
            "d_head": 16,
            "heads": 2,
            "orders": [2, 3],
            "rows": [257, 263],
            "seed": 0,
            "table_bits": 4,
        },
    )
    base.update(overrides)
    return T64CSConfig(**base)


class TestKernelOptimizationsInc2(unittest.TestCase):
    def test_vectorized_route_telemetry_exact_parity(self):
        torch.manual_seed(1997)
        b, s, k, e = 8, 32, 1, 10
        idx_steps = [torch.randint(0, e, (b * s, k)) for _ in range(10)]
        orig_fn = mla._window_hits  # ensure module loaded
        ref = mla.route_telemetry(idx_steps, b, s, e, k, 2.0, 297216)
        vec = kopt.vectorized_route_telemetry(idx_steps, b, s, e, k, 2.0, 297216)
        self.assertEqual(ref["routed_steps"], vec["routed_steps"])
        self.assertAlmostEqual(ref["entropy_mean"], vec["entropy_mean"], places=6)
        self.assertAlmostEqual(ref["entropy_min"], vec["entropy_min"], places=6)
        self.assertAlmostEqual(ref["overflow_mean"], vec["overflow_mean"], places=6)
        self.assertAlmostEqual(ref["consecutive_reuse_mean"], vec["consecutive_reuse_mean"], places=6)
        for c in (0, 1, 2):
            key = f"bytes_per_token_cache{c}"
            self.assertAlmostEqual(ref[key], vec[key], places=1)

    def test_apply_rope_single_parity(self):
        for dev in _test_devices():
            torch.manual_seed(42)
            q = torch.randn(2, 8, 32, 64, device=dev, requires_grad=True)
            k_dummy = q[:, :1].detach().clone()
            cos = torch.randn(32, 64, device=dev)
            sin = torch.randn(32, 64, device=dev)
            q_ref, _ = apply_rotary_pos_emb(q, k_dummy, cos, sin)
            g = torch.randn_like(q_ref)
            q_ref.backward(g)
            grad_ref = q.grad.clone()

            q.grad = None
            q_fast = kopt.apply_rope_single(q, cos, sin)
            q_fast.backward(g)
            self.assertTrue(torch.allclose(q_ref, q_fast, atol=1e-6, rtol=1e-6))
            self.assertTrue(torch.allclose(grad_ref, q.grad, atol=1e-6, rtol=1e-6))

    def test_chunked_and_bf16_cross_entropy_parity(self):
        for dev in _test_devices():
            torch.manual_seed(123)
            logits_ref = torch.randn(4, 128, 512, device="cpu", requires_grad=True)
            logits_chk = logits_ref.detach().to(dev).requires_grad_(True)
            targets_cpu = torch.randint(0, 512, (4, 128), device="cpu")
            targets_cpu[0, :10] = -100
            targets_dev = targets_cpu.to(dev)

            # Use CPU as reference oracle because PyTorch 2.1.1 MPS F.cross_entropy has a known divisor bug with ignore_index
            loss_ref = F.cross_entropy(logits_ref.float().reshape(-1, 512), targets_cpu.reshape(-1), ignore_index=-100)
            loss_ref.backward()

            loss_chk = kopt.chunked_fp32_cross_entropy(logits_chk, targets_dev, chunk_tokens=100)
            loss_chk.backward()

            self.assertAlmostEqual(float(loss_ref.item()), float(loss_chk.cpu().item()), places=5)
            self.assertTrue(torch.allclose(logits_ref.grad, logits_chk.grad.cpu(), atol=1e-5, rtol=1e-5))

    def test_inplace_grad_embedding_multi_microbatch_accumulation(self):
        for dev in _test_devices():
            torch.manual_seed(99)
            w_ref = torch.randn(503, 64, device=dev, requires_grad=True)
            w_opt = w_ref.detach().clone().requires_grad_(True)
            proj = torch.randn(64, 32, device=dev)

            for micro in range(4):
                idx = torch.randint(0, 503, (8, 32), device=dev)
                out_ref = (F.embedding(idx, w_ref) @ proj).pow(2).mean() / 4.0
                out_ref.backward()

                out_opt = (kopt.inplace_grad_embedding(idx, w_opt) @ proj).pow(2).mean() / 4.0
                out_opt.backward()
                self.assertTrue(torch.allclose(out_ref, out_opt, atol=1e-6, rtol=1e-6))

            self.assertIsNotNone(w_opt.grad)
            self.assertTrue(torch.allclose(w_ref.grad, w_opt.grad, atol=1e-5, rtol=1e-5))

    def test_fast_fake_quant_2d_and_3d_bit_identical(self):
        for dev in _test_devices():
            torch.manual_seed(77)
            w2_ref = torch.randn(128, 192, device=dev, requires_grad=True)
            w2_opt = w2_ref.detach().clone().requires_grad_(True)
            g2 = torch.randn_like(w2_ref)

            q2_ref = fake_quantize_tile_int4(w2_ref)
            q2_ref.backward(g2)
            q2_opt = kopt.fast_fake_quantize_tile_int4_pytorch(w2_opt)
            q2_opt.backward(g2)
            self.assertTrue(torch.equal(q2_ref, q2_opt))
            self.assertTrue(torch.equal(w2_ref.grad, w2_opt.grad))

            # Stacked 3D expert weights (E, din, dout)
            w3_ref = torch.randn(6, 128, 192, device=dev, requires_grad=True)
            w3_opt = w3_ref.detach().clone().requires_grad_(True)
            g3 = torch.randn_like(w3_ref)

            q3_ref = _fq_stacked(w3_ref)
            q3_ref.backward(g3)
            q3_opt = kopt.fast_fq_stacked_pytorch(w3_opt)
            q3_opt.backward(g3)
            self.assertTrue(torch.equal(q3_ref, q3_opt))
            self.assertTrue(torch.equal(w3_ref.grad, w3_opt.grad))

    def test_moe_compact_and_grouped_mm_parity(self):
        for dev in _test_devices():
            torch.manual_seed(2026)
            cfg = _tiny_a2_cfg()
            model_ref = T64CSHybrid(cfg).to(dev)
            pool_ref = model_ref.blocks[0].experts
            pool_ref.dispatch_mode = "static"
            pool_cmp = copy.deepcopy(pool_ref)
            pool_grp = copy.deepcopy(pool_ref)

            n, d = 64, cfg.d_model
            cap = 16
            x_ref = torch.randn(n, d, device=dev, requires_grad=True)
            x_cmp = x_ref.detach().clone().requires_grad_(True)
            x_grp = x_ref.detach().clone().requires_grad_(True)
            idx = torch.randint(0, cfg.num_experts, (n, 1), device=dev)
            weights = torch.rand(n, 1, device=dev, requires_grad=True)
            w_cmp = weights.detach().clone().requires_grad_(True)
            w_grp = weights.detach().clone().requires_grad_(True)
            grad_y = torch.randn(n, d, device=dev)

            y_ref, drop_ref = pool_ref(x_ref, idx, weights, cap, qat=True)
            y_ref.backward(grad_y)

            y_cmp, drop_cmp = kopt.moe_forward_compact(pool_cmp, x_cmp, idx, w_cmp, cap, qat=True)
            y_cmp.backward(grad_y)

            y_grp, drop_grp = kopt.moe_forward_grouped_mm(pool_grp, x_grp, idx, w_grp, cap, qat=True)
            y_grp.backward(grad_y)

            self.assertAlmostEqual(float(drop_ref.item()), float(drop_cmp.item()), places=6)
            self.assertAlmostEqual(float(drop_ref.item()), float(drop_grp.item()), places=6)
            self.assertTrue(torch.allclose(y_ref, y_cmp, atol=1e-5, rtol=1e-5))
            self.assertTrue(torch.allclose(y_ref, y_grp, atol=1e-5, rtol=1e-5))
            self.assertTrue(torch.allclose(x_ref.grad, x_cmp.grad, atol=1e-5, rtol=1e-5))
            self.assertTrue(torch.allclose(x_ref.grad, x_grp.grad, atol=1e-5, rtol=1e-5))
            self.assertTrue(torch.allclose(pool_ref.w_gate_up.grad, pool_cmp.w_gate_up.grad, atol=1e-4, rtol=1e-4))
            self.assertTrue(torch.allclose(pool_ref.w_gate_up.grad, pool_grp.w_gate_up.grad, atol=1e-4, rtol=1e-4))

    def test_moe_compact_overflow_matches_static_reference(self):
        torch.manual_seed(2026)
        cfg = _tiny_a2_cfg()
        model_ref = T64CSHybrid(cfg)
        pool_ref = model_ref.blocks[0].experts
        pool_ref.dispatch_mode = "static"
        pool_opt = copy.deepcopy(pool_ref)
        n, d, capacity = 64, cfg.d_model, 16
        x_ref = torch.randn(n, d, requires_grad=True)
        x_opt = x_ref.detach().clone().requires_grad_(True)
        idx = torch.randint(0, cfg.num_experts, (n, 1))
        idx[:40] = 0
        weights = torch.rand(n, 1, requires_grad=True)
        weights_opt = weights.detach().clone().requires_grad_(True)
        grad_y = torch.randn(n, d)

        y_ref, drop_ref = pool_ref(x_ref, idx, weights, capacity, qat=True)
        y_opt, drop_opt = kopt.moe_forward_compact(pool_opt, x_opt, idx, weights_opt, capacity, qat=True)
        y_ref.backward(grad_y)
        y_opt.backward(grad_y)

        self.assertGreater(float(drop_ref.item()), 0.0)
        self.assertAlmostEqual(float(drop_ref.item()), float(drop_opt.item()), places=6)
        self.assertTrue(torch.allclose(y_ref, y_opt, atol=1e-5, rtol=1e-5))
        self.assertTrue(torch.allclose(x_ref.grad, x_opt.grad, atol=1e-5, rtol=1e-5))
        self.assertTrue(torch.allclose(pool_ref.w_gate_up.grad, pool_opt.w_gate_up.grad, atol=1e-4, rtol=1e-4))
        self.assertTrue(torch.allclose(pool_ref.w_down.grad, pool_opt.w_down.grad, atol=1e-4, rtol=1e-4))
        with torch.no_grad():
            y_ref_eval, drop_ref_eval = pool_ref(x_ref, idx, weights, capacity, qat=True)
            y_opt_eval, drop_opt_eval = kopt.moe_forward_compact(
                pool_opt, x_opt, idx, weights_opt, capacity, qat=True
            )
        self.assertAlmostEqual(float(drop_ref_eval.item()), float(drop_opt_eval.item()), places=6)
        self.assertTrue(torch.allclose(y_ref_eval, y_opt_eval, atol=1e-5, rtol=1e-5))

    def test_end_to_end_model_flags_fwd_bwd_parity(self):
        for dev in _test_devices():
            torch.manual_seed(1997)
            cfg = _tiny_a2_cfg()
            m_ref = T64CSHybrid(cfg).to(dev)
            m_ref.enable_qat(True)
            m_ref.moe_dispatch = "static"
            for b in m_ref.blocks:
                if b.experts is not None:
                    b.experts.dispatch_mode = "static"

            m_opt = copy.deepcopy(m_ref)
            flags = [
                "defer_telemetry",
                "sdpa_enable_gqa",
                "fused_ce_chunked",
                "qat_loop_cache",
                "engram_sparse_adam",
                "moe_grouped_mm",
                "pack_projections",
            ]
            ctx = kopt.apply_optimizations(m_opt, cfg, flags, device=dev)

            # Verify state_dict keys are 100% identical
            self.assertEqual(list(m_ref.state_dict().keys()), list(m_opt.state_dict().keys()))

            x = torch.randint(0, cfg.vocab_size, (4, 16), device=dev)
            y = torch.randint(0, cfg.vocab_size, (4, 16), device=dev)
            left = torch.randint(0, cfg.vocab_size, (4, 2), device=dev)

            logits_ref, aux_ref = m_ref(x, left_ctx=left)
            loss_ref = F.cross_entropy(logits_ref.float().reshape(-1, cfg.vocab_size), y.reshape(-1)) + 0.01 * aux_ref
            loss_ref.backward()

            m_opt.collect_stats = False
            logits_opt, aux_opt = m_opt(x, left_ctx=left)
            loss_opt = ctx["loss_fn"](logits_opt, y) + 0.01 * aux_opt
            loss_opt.backward()

            self.assertTrue(torch.allclose(logits_ref, logits_opt, atol=1e-4, rtol=1e-4))
            self.assertTrue(torch.allclose(aux_ref, aux_opt, atol=1e-5, rtol=1e-5))
            for (n1, p1), (n2, p2) in zip(m_ref.named_parameters(), m_opt.named_parameters()):
                self.assertEqual(n1, n2)
                if p1.grad is not None:
                    self.assertIsNotNone(p2.grad, f"Missing grad for {n2}")
                    self.assertTrue(
                        torch.allclose(p1.grad, p2.grad, atol=1e-4, rtol=1e-4),
                        f"Grad mismatch on {n1} ({dev}): max diff {float((p1.grad - p2.grad).abs().max()):.3e}",
                    )


if __name__ == "__main__":
    unittest.main()
