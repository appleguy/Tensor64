"""T1 router reduction and the document stream shared by the two runs."""
import unittest
from types import SimpleNamespace

import numpy as np
import torch

from experiments.t1 import HOLD, LENGTH, Stream, layer_balance, lr, train_step


class RouterTest(unittest.TestCase):
    def test_opposing_layers(self):
        # Two layers use disjoint sets of four. Pooled shares look exactly fair.
        x = torch.tensor([1.] * 4 + [-1.] * 4).repeat(8, 1)
        routes = (x.requires_grad_(), (-x).detach().requires_grad_())
        local, pooled = layer_balance(routes, compare=True)
        self.assertAlmostEqual(pooled.item(), 4., places=5)
        self.assertAlmostEqual(local.item(), 8. / (1 + np.exp(-2.)), places=5)
        local.backward()
        self.assertTrue((routes[0].grad[:, :4] > 0).all())
        self.assertTrue((routes[1].grad[:, :4] < 0).all())

    def test_matches_layerwise_reference_with_gradients(self):
        # Different token assignments within layers, not a loss per row/document.
        rng = torch.Generator().manual_seed(123)
        routes = tuple(torch.randn(32, 24, generator=rng).requires_grad_() for _ in range(12))
        actual, pooled = layer_balance(routes, compare=True)

        def reference(logits):
            prob = logits.softmax(-1)
            chosen = prob.topk(4).indices
            mass = torch.nn.functional.one_hot(chosen, 24).float().mean(0)
            return (mass * prob.mean(0)).sum() * 24

        expected = torch.stack([reference(row) for row in routes]).mean()
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(pooled, reference(torch.cat(routes)))
        torch.testing.assert_close(torch.autograd.grad(actual, routes), torch.autograd.grad(expected, routes))
        fp32, _ = layer_balance([row.bfloat16() for row in routes])
        self.assertEqual(fp32.dtype, torch.float32)
        self.assertFalse(pooled.requires_grad)

    def test_equivalent_when_layers_agree(self):
        row = torch.arange(24.).expand(16, -1)
        local, pooled = layer_balance([row] * 12, compare=True)
        torch.testing.assert_close(local, pooled)

    def test_fork_step_uses_local_gradient_only(self):
        class Opposite(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.row = torch.nn.Parameter(torch.tensor([1.] * 4 + [-1.] * 4))

            def forward(self, x, **kwargs):
                a = self.row.expand(x.numel(), -1)
                return SimpleNamespace(logits=torch.zeros(*x.shape, 8),
                                       aux_loss=4. + self.row.sum(), router_logits=(a, -a))

        model = Opposite()
        opt = torch.optim.SGD(model.parameters(), lr=0.)
        rec = train_step(model, opt, torch.zeros(3, 4, 8, dtype=torch.long), 17, layer_aux=True)
        self.assertEqual(rec["hf_pooled_aux"], 4.)
        self.assertAlmostEqual(rec["fp32_pooled_aux"], 4., places=5)
        self.assertAlmostEqual(rec["aux"], 8. / (1 + np.exp(-2.)), places=5)
        self.assertEqual(rec["lr"], lr(17))
        p = 1. / (1 + np.exp(-2.))
        grad = .01 * 2 * p * (1. - p)
        self.assertAlmostEqual(model.row.grad[0].item(), grad, places=7)
        self.assertAlmostEqual(model.row.grad[4].item(), -grad, places=7)


class StreamTest(unittest.TestCase):
    def test_resume_inside_document_after_prefetch(self):
        long_doc = np.arange(8, 8 + LENGTH + 3, dtype=np.int32)
        short_doc = np.array([12, 13, 14], dtype=np.int32)

        class Text:
            docs = {"fineweb": SimpleNamespace(order=range(HOLD + 1024))}

            def read(self, name, start, stop):
                return [long_doc if i == HOLD else short_doc for i in range(start, stop)]

        s = Stream(Text())
        first = s.take("fineweb", LENGTH)
        self.assertEqual(first[1, 0, -1], long_doc[LENGTH])
        frozen = {k: list(v) for k, v in s.cursor.items()}
        next_part = s.take("fineweb", LENGTH)
        np.testing.assert_array_equal(next_part[1, 0, :6], [long_doc[-2], long_doc[-1], 1, 13, 14, 1])
        np.testing.assert_array_equal(next_part[2, 0, :6], [0, 1, 2, 0, 1, 2])
        restored = Stream(Text(), cursor=frozen)
        np.testing.assert_array_equal(restored.take("fineweb", LENGTH), next_part)
        self.assertEqual(s.cursor, restored.cursor)


if __name__ == "__main__":
    unittest.main()
