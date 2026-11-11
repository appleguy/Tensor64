import unittest
import torch
from codesign.numerics_v1 import cuda_qat, shared_qat


class TestCandidate(unittest.TestCase):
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

    def test_fullgraph(self):
        x = torch.randn(2, 68)
        w = torch.randn(16, 68) * .1
        compiled = torch.compile(cuda_qat.linear_fp64_ste, backend='eager', fullgraph=True)
        self.assertTrue(torch.equal(compiled(x, w), cuda_qat.linear_fp64_ste(x, w)))
        compiled_kv = torch.compile(cuda_qat.kv_ste, backend='eager', fullgraph=True)
        self.assertTrue(torch.equal(compiled_kv(x), cuda_qat.kv_ste(x)))


if __name__ == '__main__': unittest.main()
