"""Autograd parity for E3 update weighting and the trainer's chunked CE."""
import unittest

try:
    import torch
    import torch.nn.functional as F
except ImportError:
    torch = None


@unittest.skipIf(torch is None, 'PyTorch is not installed')
class GlobalTargetTorchTest(unittest.TestCase):
    def test_fused_ce_and_unequal_microbatch_gradients(self):
        from experiments.t64_quality.kernel_optimizations import chunked_fp32_cross_entropy
        from experiments.teacher_transfer_v1.tokenizer_choice_v1.e3_mellum.global_target_ce import global_target_loss
        torch.set_num_threads(1)
        x = torch.tensor([[1., 0.], [0., 1.], [1., 1.], [2., -1.], [-1., 2.], [1., -2.]])
        labels = torch.tensor([0, 1, 2, 1, -100, -100])
        initial = torch.tensor([[.2, -.3, .4], [.7, .1, -.2]])
        def gradient(mode):
            w = initial.clone().requires_grad_(True)
            if mode == 'oracle':
                loss = F.cross_entropy(x @ w, labels) + .2 * w.square().sum()
                loss.backward()
            else:
                for lo, hi in ((0, 3), (3, 6)):
                    logits, target = x[lo:hi] @ w, labels[lo:hi]
                    nll = chunked_fp32_cross_entropy(logits, target, chunk_tokens=2)
                    aux = w.square().sum()
                    loss = (global_target_loss(nll, aux, (target != -100).sum(), 4, 2, .2)
                            if mode == 'weighted' else (nll + .2 * aux) / 2)
                    loss.backward()
            return w.grad
        expected, actual, old = gradient('oracle'), gradient('weighted'), gradient('old')
        self.assertTrue(torch.allclose(actual, expected, atol=1e-6, rtol=1e-6))
        self.assertGreater(float((old - expected).abs().max()), .01)


if __name__ == '__main__':
    unittest.main()
