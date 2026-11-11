"""CPU check of the projection used by the experimental G3 CUDA path."""
import unittest
import torch

from codesign.numerics_v1.cuda_qat import linear_batched_fp64_ste
from codesign.numerics_v1.shared_qat_integration import shared_c_qat
from experiments.t64_quality.t64cs_hybrid import SwiGLU


class G3CudaIntegrationTest(unittest.TestCase):
    def test_g3_ffn_matches_cpu_reference_and_has_gradients(self):
        torch.manual_seed(1996)
        model = SwiGLU(64, 64)
        x = torch.randn(2, 64, requires_grad=True)
        with shared_c_qat(model, g3_attention=True, g3_ops=True):
            expected = model(x, qat=True)
        with shared_c_qat(model, g3_attention=True, g3_ops=True,
                          _linear=linear_batched_fp64_ste, _device='cpu'):
            actual = model(x, qat=True)
            self.assertTrue(torch.equal(actual, expected))
            actual.sum().backward()
            self.assertTrue(torch.isfinite(x.grad).all())
            self.assertGreater(x.grad.abs().sum().item(), 0)
        self.assertNotIn('_shared_c_qat_active', model.__dict__)


if __name__ == '__main__':
    unittest.main()
