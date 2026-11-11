import unittest
import torch
from codesign.numerics_v1 import cuda_qat
from codesign.numerics_v1.cuda_qat_integration import _install, experimental_cuda_qat
from codesign.numerics_v1.shared_qat_integration import shared_c_qat
from experiments.t64_quality.t64cs_hybrid import SwiGLU, StreamedExpertPool, T64CSConfig, T64CSHybrid, attention
from experiments.t64_quality.model import T64Q1Attention


class TestIntegration(unittest.TestCase):
    def test_cpu_hooks_match_and_compile(self):
        torch.manual_seed(9)
        f = SwiGLU(16, 16)
        x = torch.randn(2, 16, requires_grad=True)
        with shared_c_qat(f): expected = f(x, qat=True)
        for linear in (cuda_qat.linear_fp64_ste, cuda_qat.linear_int8_ste,
                       cuda_qat.linear_batched_fp64_ste, cuda_qat.linear_chunk_ste):
            with _install(f, linear, cuda_qat.kv_ste):
                out = f(x, qat=True)
                self.assertTrue(torch.equal(out, expected))
                compiled = torch.compile(f, backend='eager', fullgraph=True)
                self.assertTrue(torch.equal(compiled(x, qat=True), expected))
                out.sum().backward(retain_graph=True)
                self.assertTrue(torch.isfinite(x.grad).all())
            self.assertNotIn('_shared_c_qat_active', f.__dict__)

    def test_attention_and_expert_match_cpu_hooks(self):
        torch.manual_seed(10)
        cfg = T64CSConfig(d_model=32, n_heads=4, n_kv_heads=2, head_dim=8)
        attn = T64Q1Attention(cfg.attention_config())
        x = torch.randn(1, 3, 32)
        cos, sin = torch.ones(3, 8), torch.zeros(3, 8)
        with shared_c_qat(attn): expected, kv = attention(attn, x, cos, sin, True)
        with _install(attn, cuda_qat.linear_int8_ste, cuda_qat.kv_ste):
            actual, kv2 = attention(attn, x, cos, sin, True)
            self.assertTrue(torch.equal(actual, expected))
            self.assertTrue(all(torch.equal(a, b) for a, b in zip(kv, kv2)))
            reused, _ = attention(attn, x, cos, sin, True, kv=kv2)
            self.assertTrue(torch.equal(actual, reused))
        pool = StreamedExpertPool(16, 16, 2)
        torch.nn.init.normal_(pool.w_gate_up, std=.1)
        torch.nn.init.normal_(pool.w_down, std=.1)
        x = torch.randn(2, 16); idx = torch.tensor([[0], [1]]); weights = torch.ones(2, 1)
        with shared_c_qat(pool): expected, _ = pool(x, idx, weights, 1, qat=True)
        with _install(pool, cuda_qat.linear_int8_ste, cuda_qat.kv_ste):
            actual, _ = pool(x, idx, weights, 1, qat=True)
            self.assertTrue(torch.equal(actual, expected))

    def test_attention_fullgraph(self):
        torch.manual_seed(11)
        cfg = T64CSConfig(d_model=32, n_heads=4, n_kv_heads=2, head_dim=8)
        attn = T64Q1Attention(cfg.attention_config())
        x = torch.randn(1, 3, 32)
        cos, sin = torch.ones(3, 8), torch.zeros(3, 8)
        with _install(attn, cuda_qat.linear_batched_fp64_ste, cuda_qat.kv_ste):
            def forward(x): return attention(attn, x, cos, sin, True)[0]
            compiled = torch.compile(forward, backend='eager', fullgraph=True)
            self.assertTrue(torch.equal(compiled(x), forward(x)))

    def test_static_expert_fullgraph(self):
        torch.manual_seed(12)
        pool = StreamedExpertPool(16, 16, 2)
        torch.nn.init.normal_(pool.w_gate_up, std=.1)
        torch.nn.init.normal_(pool.w_down, std=.1)
        pool.dispatch_mode = 'static'
        x = torch.randn(2, 16); idx = torch.tensor([[0], [1]]); weights = torch.ones(2, 1)
        with _install(pool, cuda_qat.linear_batched_fp64_ste, cuda_qat.kv_ste):
            def forward(x): return pool(x, idx, weights, 1, qat=True, collect_stats=False)[0]
            compiled = torch.compile(forward, backend='eager', fullgraph=True)
            self.assertTrue(torch.equal(compiled(x), forward(x)))

    def test_small_complete_hybrid_static_moe_fullgraph(self):
        torch.manual_seed(13)
        cfg = T64CSConfig(vocab_size=32, d_model=32, n_heads=4, n_kv_heads=2, head_dim=8,
                          n_physical_layers=1, loops=1, shared_ffn_hidden=32,
                          use_moe=True, num_experts=2, expert_ffn_hidden=32, top_k=1, use_engram=False)
        model = T64CSHybrid(cfg).eval()
        model.enable_qat()
        for module in model.modules():
            if isinstance(module, StreamedExpertPool): module.dispatch_mode = 'static'
        tokens = torch.tensor([[3, 5, 8]])
        with shared_c_qat(model):
            reference = model(tokens)[0]
        with _install(model, cuda_qat.linear_batched_fp64_ste, cuda_qat.kv_ste):
            output = model(tokens)[0]
            compiled = torch.compile(model, backend='eager', fullgraph=True)
            compiled_output = compiled(tokens)[0]
            self.assertTrue(torch.equal(output, reference))
            self.assertTrue(torch.equal(output, compiled_output))
            compiled_output.sum().backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))

    def test_default_uses_batched_candidate(self):
        import inspect
        self.assertEqual(inspect.signature(experimental_cuda_qat).parameters['method'].default, 'batched_fp64')

    def test_rejects_cpu(self):
        with self.assertRaisesRegex(ValueError, 'CUDA float32'):
            with experimental_cuda_qat(SwiGLU(16, 16)): pass


if __name__ == '__main__': unittest.main()
