"""Response-only, full-vocabulary T1 distillation checks on synthetic logits."""
import unittest

import torch

from experiments.t1_arc_free import reply_ce


class TeacherLossTest(unittest.TestCase):
    def test_analytic_blend_on_reply_and_eos_only(self):
        student = torch.randn(2, 4, 16384, requires_grad=True)
        y = torch.tensor([[-100, 17, 1, -100], [-100, -100, 16383, 1]])
        mask = y != -100
        target = torch.randn(4, 16384).softmax(-1)
        loss, hard, soft = reply_ce(student, y, target)
        logp = student[mask].log_softmax(-1)
        torch.testing.assert_close(hard, -logp[torch.arange(4), y[mask]].mean())
        torch.testing.assert_close(soft, -(logp * target).sum(-1).mean())
        loss.backward()
        self.assertFalse(student.grad[~mask].any())
        mix = .7 * torch.nn.functional.one_hot(y[mask], 16384) + .3 * target
        torch.testing.assert_close(student.grad[mask], (logp.exp() - mix) / 4)

    def test_rejects_unmasked_or_trainable_teacher(self):
        student = torch.zeros(1, 2, 4)
        y = torch.tensor([[-100, 1]])
        for target in (torch.zeros(2, 4), torch.zeros(1, 4, requires_grad=True)):
            with self.assertRaises(AssertionError):
                reply_ce(student, y, target)


if __name__ == "__main__":
    unittest.main()
