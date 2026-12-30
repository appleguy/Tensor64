"""Numerical and mask tests for the training loss. No model text or benchmark items."""
from types import SimpleNamespace
import unittest

import torch
from torch.nn import functional as F
import t1_reply_ul as ul


class ReplyLoss(unittest.TestCase):
    def test_competitors(self):
        labels = torch.tensor([[-100, 2, 3, 4, 2, 3, 4, 2, 3, 5, 2, 3, 1],
                               [2, 3, 5, 1, 2, 3, 4, -100, 2, 3, 6, 1, -100]])
        # A correct repeated trigram is never penalized. Repeated rivals count once.
        self.assertEqual(ul.candidates(labels).tolist(), [[9, 4], [12, 4], [12, 5]])

    def test_loss_gradient_and_mask(self):
        y = torch.tensor([[-100, 2, 3, 4, 2, 3, 1, -100]])
        logits = torch.zeros(1, 8, 6, requires_grad=True)
        ce, penalty = ul.objective(logits, y, ul.candidates(y))
        torch.testing.assert_close(ce, F.cross_entropy(logits[0], y[0]))
        torch.testing.assert_close(penalty, -torch.log(torch.tensor(5/6)) / 6)
        grad = torch.autograd.grad(penalty, logits, retain_graph=True)[0]
        self.assertGreater(grad[0, 6, 4].item(), 0)
        self.assertLess(grad[0, 6, 1].item(), 0)
        self.assertFalse(grad[0, :6].any())
        (ce + penalty).backward()
        self.assertFalse(logits.grad[y == -100].any())

    def test_confident_wrong_copy(self):
        y = torch.tensor([[2, 2, 2, 3, 1]])
        logits = torch.zeros(1, 5, 6)
        logits[0, 3, 2] = 1000
        logits.requires_grad_()
        _, penalty = ul.objective(logits, y, ul.candidates(y))
        penalty.backward()
        self.assertTrue(torch.isfinite(penalty))
        self.assertGreater(logits.grad[0, 3, 2].item(), .19)

    def test_fit_hook(self):
        class Net(torch.nn.Embedding):
            def forward(self, x):
                return super().forward(x), self.weight.new_zeros(()), None

        y = torch.tensor([[2, 3, 2, 3, 1]])
        plain = torch.tensor([[2, 3, 4, 5, 1]])
        trainer = SimpleNamespace(PEAK_LR=1.6e-4)
        data = [(y, y), (plain, plain)]
        info = ul.install(trainer, data)
        self.assertEqual((info["ul_candidates"], info["ul_positions"], info["ul_updates"]), (1, 1, 1))
        net = Net(6, 6)
        opt = torch.optim.AdamW(net.parameters())
        for i, (x, target) in enumerate(data, 1):
            expected = F.cross_entropy(net(x)[0][0], target[0]).detach()
            record = trainer.update(net, opt, x, target, i, len(data))
            torch.testing.assert_close(record[0], expected)
            self.assertEqual(record.shape, (3,))
        self.assertGreater(ul.metrics()["step_reply_ul"][0], 0.)
        self.assertEqual(ul.metrics()["step_reply_ul"][1], 0.)


if __name__ == "__main__":
    unittest.main()

# tensor64-training-lead-2 · Codex GPT-6 · 01a2c2f8-269f-7f31-be0d-9bfe3b3ee649 · trial-dlq.12.53.3
