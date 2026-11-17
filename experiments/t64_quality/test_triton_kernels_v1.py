"""Unit and parameterized numerical parity tests (CPU + MPS, fp32 + bf16) for triton_kernels_v1.py (Increment 3)."""

from __future__ import annotations

import ast
import copy
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

from experiments.t64_quality import kernel_optimizations as kopt
from experiments.t64_quality import triton_kernels_v1 as tk
from experiments.t64_quality.engram_v2 import (
    EngramV2,
    engram_v2_indices,
    fake_quant_rows,
)
from experiments.t64_quality.model import fake_quantize_tile_int4
from experiments.t64_quality.qat_bits_v1 import fake_quantize_tile_bits
from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid, _fq_stacked


def _test_devices():
    devs = [torch.device("cpu")]
    if torch.backends.mps.is_available():
        devs.append(torch.device("mps"))
    return devs


class TestTritonKernelsV1(unittest.TestCase):
    def test_triton_jit_ast_definitions_valid(self):
        """Verify all @triton.jit kernel definitions in triton_kernels_v1.py parse cleanly and have expected signatures."""
        src = Path(tk.__file__).read_text(encoding="utf-8")
        tree = ast.parse(src)
        jit_funcs = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                for dec in node.decorator_list:
                    if isinstance(dec, ast.Attribute) and dec.attr == "jit":
                        jit_funcs[node.name] = [a.arg for a in node.args.args]
        expected = {
            "_tile_fake_quant_2d_kernel",
            "_tile_fake_quant_3d_stacked_kernel",
            "_swiglu_packed_fwd_kernel",
            "_swiglu_packed_bwd_kernel",
            "_moe_top1_unpermute_scale_fwd_kernel",
            "_engram_row_fake_quant_kernel",
            "_engram_rms_gated_add_fwd_kernel",
            "_cross_entropy_fwd_bwd_kernel",
        }
        self.assertTrue(expected.issubset(set(jit_funcs.keys())), f"Missing Triton kernels: {expected - set(jit_funcs.keys())}")

    def test_parameterized_tile_fake_quant_2d_and_3d_fwd_bwd(self):
        """Test 2D and 3D stacked tile fake-quantization across shapes and bit-widths (bits in {3, 4, 8})."""
        for dev in _test_devices():
            for bits in (3, 4, 8):
                for rows, cols in ((64, 128), (512, 640), (512, 704)):
                    torch.manual_seed(100 + bits + rows)
                    w_ref = torch.randn(rows, cols, device=dev, requires_grad=True)
                    w_opt = w_ref.detach().clone().requires_grad_(True)
                    g = torch.randn_like(w_ref)

                    q_ref = fake_quantize_tile_int4(w_ref) if bits == 4 else fake_quantize_tile_bits(w_ref, bits)
                    q_ref.backward(g)

                    q_opt = tk.triton_fake_quant_tile_int4(w_opt, bits=bits)
                    q_opt.backward(g)

                    self.assertTrue(torch.equal(q_ref, q_opt), f"2D mismatch bits={bits} shape=({rows},{cols}) dev={dev}")
                    self.assertTrue(torch.equal(w_ref.grad, w_opt.grad))

            # 3D stacked MoE expert weights (E, din, dout) across different expert counts & widths
            for e, din, dout in ((6, 64, 128), (10, 512, 640), (16, 256, 384)):
                torch.manual_seed(200 + e + din)
                w3_ref = torch.randn(e, din, dout, device=dev, requires_grad=True)
                w3_opt = w3_ref.detach().clone().requires_grad_(True)
                g3 = torch.randn_like(w3_ref)

                q3_ref = _fq_stacked(w3_ref)
                q3_ref.backward(g3)

                q3_opt = tk.triton_fq_stacked_int4(w3_opt, bits=4)
                q3_opt.backward(g3)

                self.assertTrue(torch.equal(q3_ref, q3_opt), f"3D mismatch shape=({e},{din},{dout}) dev={dev}")
                self.assertTrue(torch.equal(w3_ref.grad, w3_opt.grad))

    def test_fused_swiglu_packed_fwd_bwd_fp32_and_bf16(self):
        """Test fused_swiglu_packed forward and analytical backward in fp32 (atol=1e-5) and bf16 (atol=1.5e-2)."""
        for dev in _test_devices():
            for hidden in (64, 640, 704, 1344):
                torch.manual_seed(300 + hidden)
                gu_ref = torch.randn(16, hidden * 2, device=dev, dtype=torch.float32, requires_grad=True)
                gu_opt = gu_ref.detach().clone().requires_grad_(True)
                dout = torch.randn(16, hidden, device=dev, dtype=torch.float32)

                g_r, u_r = gu_ref.chunk(2, dim=-1)
                y_ref = F.silu(g_r) * u_r
                y_ref.backward(dout)

                y_opt = tk.fused_swiglu_packed(gu_opt)
                y_opt.backward(dout)

                self.assertTrue(torch.allclose(y_ref, y_opt, atol=1e-5, rtol=1e-5))
                self.assertTrue(torch.allclose(gu_ref.grad, gu_opt.grad, atol=1e-5, rtol=1e-5))

                # bf16 check on CPU
                if dev.type == "cpu":
                    gu_bf_ref = gu_ref.detach().to(torch.bfloat16).requires_grad_(True)
                    gu_bf_opt = gu_ref.detach().to(torch.bfloat16).requires_grad_(True)
                    dout_bf = dout.to(torch.bfloat16)

                    gb, ub = gu_bf_ref.chunk(2, dim=-1)
                    yb_ref = F.silu(gb) * ub
                    yb_ref.backward(dout_bf)

                    yb_opt = tk.fused_swiglu_packed(gu_bf_opt)
                    yb_opt.backward(dout_bf)

                    self.assertTrue(torch.allclose(yb_ref, yb_opt, atol=1e-2, rtol=1e-2))
                    self.assertTrue(torch.allclose(gu_bf_ref.grad, gu_bf_opt.grad, atol=1.5e-2, rtol=1.5e-2))

    def test_vectorized_engram_v2_hash_and_forward_parameterized(self):
        """Test vectorized_engram_v2_indices and engram_v2_forward_fast across orders, heads, d_head, and table_bits."""
        for dev in _test_devices():
            for orders, heads, d_head, bits in (
                ((2, 3), 4, 64, 4),
                ((2, 3, 4), 2, 32, 8),
                ((2,), 4, 64, 16),
            ):
                torch.manual_seed(400 + heads + d_head + bits)
                spec = {
                    "orders": list(orders),
                    "heads": heads,
                    "d_head": d_head,
                    "rows": [257] * len(orders),
                    "table_bits": bits,
                    "seed": 7,
                }
                eng_ref = EngramV2(d_model=128, vocab_size=512, spec=spec).to(dev)
                # Give v_proj non-zero weights so value path & gate gradient are exercised!
                torch.nn.init.normal_(eng_ref.v_proj.weight, mean=0.0, std=0.02)
                eng_opt = copy.deepcopy(eng_ref)

                input_ids = torch.randint(0, 512, (4, 24), device=dev)
                left_ctx = torch.randint(0, 512, (4, max(2, max(orders) - 1)), device=dev)

                # 1. Exact index identity check
                idx_ref_nested = engram_v2_indices(
                    input_ids, eng_ref.orders, eng_ref.heads, eng_ref.rows, eng_ref.sentinel, left_ctx, eng_ref.seed
                )
                idx_ref_flat = torch.stack([t for per in idx_ref_nested for t in per], dim=0)
                idx_vec = tk.vectorized_engram_v2_indices(eng_opt, input_ids, left_ctx)
                self.assertTrue(torch.equal(idx_ref_flat, idx_vec), f"Hash mismatch orders={orders} dev={dev}")

                # 2. Forward + Backward parity check (with QAT enabled)
                x_ref = torch.randn(4, 24, 128, device=dev, requires_grad=True)
                x_opt = x_ref.detach().clone().requires_grad_(True)
                grad_out = torch.randn_like(x_ref)

                out_ref, gm_ref = eng_ref(x_ref, input_ids, left_ctx=left_ctx, qat=True)
                out_ref.backward(grad_out)

                out_opt, gm_opt = tk.engram_v2_forward_fast(
                    eng_opt, x_opt, input_ids, left_ctx=left_ctx, qat=True,
                    use_inplace_grad=True, use_fast_ops=True, defer_touched=False,
                )
                out_opt.backward(grad_out)

                self.assertTrue(torch.allclose(out_ref, out_opt, atol=1e-5, rtol=1e-5))
                self.assertAlmostEqual(float(gm_ref.item()), float(gm_opt.item()), places=5)
                self.assertTrue(torch.allclose(x_ref.grad, x_opt.grad, atol=1e-5, rtol=1e-5))
                self.assertTrue(torch.allclose(eng_ref.k_proj.weight.grad, eng_opt.k_proj.weight.grad, atol=1e-4, rtol=1e-4))
                self.assertTrue(torch.allclose(eng_ref.v_proj.weight.grad, eng_opt.v_proj.weight.grad, atol=1e-4, rtol=1e-4))
                for ti in range(len(eng_ref.tables)):
                    self.assertTrue(
                        torch.allclose(eng_ref.tables[ti].grad, eng_opt.tables[ti].grad, atol=1e-5, rtol=1e-5),
                        f"Table {ti} grad mismatch orders={orders} dev={dev}",
                    )
                    self.assertTrue(
                        torch.equal(getattr(eng_ref, f"touched{ti}"), getattr(eng_opt, f"touched{ti}"))
                    )

    def test_vectorized_hash_does_not_retain_compiled_graph_outputs(self):
        eng = EngramV2(
            d_model=64,
            vocab_size=256,
            spec={"orders": [2, 3], "heads": 2, "d_head": 16, "rows": [257, 263], "seed": 7},
        )
        ids = torch.tensor([[1, 3, 5]])
        ref = engram_v2_indices(ids, eng.orders, eng.heads, eng.rows, eng.sentinel, seed=eng.seed)
        expected = torch.stack([item for order in ref for item in order])
        compiled = torch.compile(
            lambda input_ids: tk.vectorized_engram_v2_indices(eng, input_ids),
            backend="eager",
            fullgraph=True,
        )
        for _ in range(2):
            self.assertTrue(torch.equal(compiled(ids), expected))
        self.assertFalse(hasattr(eng, "_vec_hash_cache_cpu"))

    def test_moe_forward_triton_parameterized(self):
        """Test moe_forward_triton across expert counts and hidden sizes on CPU and MPS."""
        for dev in _test_devices():
            for num_experts, expert_hidden in ((6, 128), (10, 192)):
                torch.manual_seed(500 + num_experts)
                cfg = T64CSConfig(
                    vocab_size=256, d_model=64, n_heads=4, n_kv_heads=2, head_dim=16,
                    n_groups=1, loops=2, n_physical_layers=1, shared_ffn_hidden=128,
                    use_moe=True, num_experts=num_experts, expert_ffn_hidden=expert_hidden,
                    top_k=1, capacity_factor=2.0, use_engram=False,
                )
                m = T64CSHybrid(cfg).to(dev)
                pool_ref = m.blocks[0].experts
                pool_ref.dispatch_mode = "static"
                pool_tri = copy.deepcopy(pool_ref)

                n, d = 48, 64
                cap = 12
                x_ref = torch.randn(n, d, device=dev, requires_grad=True)
                x_tri = x_ref.detach().clone().requires_grad_(True)
                idx = torch.randint(0, num_experts, (n, 1), device=dev)
                w_ref = torch.rand(n, 1, device=dev, requires_grad=True)
                w_tri = w_ref.detach().clone().requires_grad_(True)
                dy = torch.randn(n, d, device=dev)

                y_ref, drop_ref = pool_ref(x_ref, idx, w_ref, cap, qat=True)
                y_ref.backward(dy)

                y_tri, drop_tri = tk.moe_forward_triton(pool_tri, x_tri, idx, w_tri, cap, qat=True)
                y_tri.backward(dy)

                self.assertAlmostEqual(float(drop_ref.item()), float(drop_tri.item()), places=6)
                self.assertTrue(torch.allclose(y_ref, y_tri, atol=1e-5, rtol=1e-5))
                self.assertTrue(torch.allclose(x_ref.grad, x_tri.grad, atol=1e-5, rtol=1e-5))
                self.assertTrue(torch.allclose(pool_ref.w_gate_up.grad, pool_tri.w_gate_up.grad, atol=1e-4, rtol=1e-4))
                self.assertTrue(torch.allclose(pool_ref.w_down.grad, pool_tri.w_down.grad, atol=1e-4, rtol=1e-4))


if __name__ == "__main__":
    unittest.main()
