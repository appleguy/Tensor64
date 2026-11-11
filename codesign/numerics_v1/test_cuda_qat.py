import unittest
import torch
from codesign.numerics_v1 import cuda_qat, shared_qat


class TestCandidate(unittest.TestCase):
    def test_div32_rounds_like_cpu_float(self):
        torch.manual_seed(16)
        x = torch.rand(20000, dtype=torch.float32) * 10 + 1e-7
        for denom in (7.0, 127.0, 8191.0):
            self.assertTrue(torch.equal(cuda_qat._div32(x, denom), x / denom))
        y = torch.rand_like(x) * 5 + 1e-6
        self.assertTrue(torch.equal(cuda_qat._div32(x, y), x / y))
        self.assertTrue(torch.equal(cuda_qat._div32(torch.ones_like(y), y), 1.0 / y))

    def test_overflow_assert_survives_inductor(self):
        checked = torch.compile(cuda_qat._checked_q6, backend='inductor', fullgraph=True)
        self.assertEqual(checked(torch.tensor([2147483647], dtype=torch.int64)).item(), 2147483647)
        with self.assertRaisesRegex(RuntimeError, 'Q6 accumulator overflow'):
            checked(torch.tensor([2147483648], dtype=torch.int64))

    def test_rejects_q6_overflow(self):
        x = torch.ones(1, 4096)
        w = torch.ones(8, 4096) * 7.0
        with self.assertRaises(OverflowError):
            shared_qat.linear_ste_from_weight(x, w)
        for method in ('linear_fp64_ste', 'linear_int8_ste', 'linear_batched_fp64_ste', 'linear_chunk_ste'):
            with self.subTest(method=method), self.assertRaisesRegex(RuntimeError, 'Q6 accumulator overflow'):
                getattr(cuda_qat, method)(x, w)

    def test_reject_unsupported_geometry(self):
        for method in ('linear_fp64_ste', 'linear_int8_ste', 'linear_batched_fp64_ste', 'linear_chunk_ste'):
            fn = getattr(cuda_qat, method)
            for x, w in ((torch.randn(2, 4), torch.randn(7, 4)),
                         (torch.randn(2, 5), torch.randn(8, 5)),
                         (torch.randn(2, 8), torch.randn(8, 4)),
                         (torch.randn(2, 4, dtype=torch.float64), torch.randn(8, 4))):
                with self.subTest(method=method, shape=x.shape), self.assertRaises(ValueError): fn(x, w)

    def test_cpu_exact_and_gradients(self):
        torch.manual_seed(17)
        for cols in (4, 64, 68, 128):
            x = torch.randn(5, cols, requires_grad=True)
            w = (torch.randn(16, cols) * .1).requires_grad_()
            x.data[0].zero_()
            a = cuda_qat.linear_fp64_ste(x, w)
            b = shared_qat.linear_ste_from_weight(x, w)
            self.assertTrue(torch.equal(a.detach().view(torch.int32), b.detach().view(torch.int32)))
            ga = torch.autograd.grad(a.sum(), (x, w), retain_graph=True)
            gb = torch.autograd.grad(b.sum(), (x, w))
            for i, j in zip(ga, gb): self.assertTrue(torch.equal(i, j))
        x = torch.randn(7, 8, requires_grad=True)
        self.assertTrue(torch.equal(cuda_qat.kv_ste(x).view(torch.int32), shared_qat.kv_ste(x).view(torch.int32)))

    def test_int8_limbs_match_cpu_reference(self):
        torch.manual_seed(123)
        for batch in (1, 15, 16, 17):
            for cols in (4, 64, 68, 132):
                x = torch.randn(batch, cols, requires_grad=True)
                x.data[0].fill_(-1)
                w = (torch.randn(16, cols) * .1).requires_grad_()
                result = cuda_qat.linear_int8_ste(x, w)
                ref = shared_qat.linear_ste_from_weight(x, w)
                self.assertTrue(torch.equal(result.detach().view(torch.int32), ref.detach().view(torch.int32)))
                grad = torch.autograd.grad(result.sum(), (x, w), retain_graph=True)
                expected = torch.autograd.grad(ref.sum(), (x, w))
                for a, b in zip(grad, expected): self.assertTrue(torch.equal(a, b))

    def test_batched_fp64_group_rounding(self):
        torch.manual_seed(93)
        for cols in (4, 64, 68, 128, 132, 704):
            x = torch.randn(3, cols, requires_grad=True)
            w = (torch.randn(16, cols) * .1).requires_grad_()
            out = cuda_qat.linear_batched_fp64_ste(x, w)
            chunk = cuda_qat.linear_chunk_ste(x, w)
            ref = shared_qat.linear_ste_from_weight(x, w)
            self.assertTrue(torch.equal(out.detach().view(torch.int32), ref.detach().view(torch.int32)))
            self.assertTrue(torch.equal(chunk.detach().view(torch.int32), ref.detach().view(torch.int32)))
            a = torch.autograd.grad(out.sum(), (x, w), retain_graph=True)
            b = torch.autograd.grad(ref.sum(), (x, w))
            for i, j in zip(a, b): self.assertTrue(torch.equal(i, j))
        chunk_fn = torch.compile(cuda_qat.linear_chunk_ste, backend='eager', fullgraph=True)
        self.assertTrue(torch.equal(chunk_fn(x, w), cuda_qat.linear_chunk_ste(x, w)))
        fn = torch.compile(cuda_qat.linear_batched_fp64_ste, backend='eager', fullgraph=True)
        self.assertTrue(torch.equal(fn(x, w), cuda_qat.linear_batched_fp64_ste(x, w)))

    def test_inductor_cpu_fullgraph_against_reference(self):
        torch.manual_seed(123)
        x = torch.randn(7, 68)
        w = torch.randn(16, 68) * .1
        expected = shared_qat.linear_ste_from_weight(x, w)
        for method in ('linear_fp64_ste', 'linear_batched_fp64_ste', 'linear_int8_ste', 'linear_chunk_ste'):
            fn = torch.compile(getattr(cuda_qat, method), backend='inductor', fullgraph=True)
            self.assertTrue(torch.equal(fn(x, w).view(torch.int32), expected.view(torch.int32)), method)

    def test_training_ffn_forward_backward(self):
        from codesign.numerics_v1.benchmark_cuda_qat_ffn import ffn_forward
        torch.manual_seed(6)
        tensors = [torch.randn(2, 16, requires_grad=True)]
        tensors += [(torch.randn(16, 16) * .1).requires_grad_() for _ in range(3)]
        def forward(*args): return ffn_forward(*args, cuda_qat.linear_batched_fp64_ste)
        out = torch.compile(forward, backend='eager', fullgraph=True)(*tensors)
        ref = ffn_forward(*tensors, shared_qat.linear_ste_from_weight)
        self.assertTrue(torch.equal(out, ref))
        for a, b in zip(torch.autograd.grad(out.sum(), tensors, retain_graph=True),
                        torch.autograd.grad(ref.sum(), tensors)):
            self.assertTrue(torch.equal(a, b))

    def test_fullgraph(self):
        x = torch.randn(2, 68)
        w = torch.randn(16, 68) * .1
        compiled = torch.compile(cuda_qat.linear_fp64_ste, backend='eager', fullgraph=True)
        self.assertTrue(torch.equal(compiled(x, w), cuda_qat.linear_fp64_ste(x, w)))
        compiled_int8 = torch.compile(cuda_qat.linear_int8_ste, backend='eager', fullgraph=True)
        self.assertTrue(torch.equal(compiled_int8(x, w), cuda_qat.linear_int8_ste(x, w)))
        compiled_kv = torch.compile(cuda_qat.kv_ste, backend='eager', fullgraph=True)
        self.assertTrue(torch.equal(compiled_kv(x), cuda_qat.kv_ste(x)))


if __name__ == '__main__': unittest.main()
