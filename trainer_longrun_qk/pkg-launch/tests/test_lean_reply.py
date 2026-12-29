"""Answer labels, 128-token limit and one-pass optimizer behavior."""
import unittest

import torch

from experiments import lean_reply as reply
from experiments import recurrent_moe as ref


class AnswerOnly(unittest.TestCase):
    def test_labels(self):
        x, y = reply.collate([([3, 4], [5, 6, 1]), ([2], [7, 1])])
        self.assertEqual(x.tolist(), [[3, 4, 5, 6], [2, 7, 0, 0]])
        self.assertEqual(y.tolist(), [[-100, 5, 6, 1], [7, 1, -100, -100]])

    def test_context(self):
        reply.collate([([4] * 126, [6, 1])])
        for pair in [([4]*127, [6, 1]), ([], [6, 1]), ([2], [1]),
                     ([2], [7, 3]), ([0], [6, 1]), ([2], [1, 1])]:
            with self.assertRaises(ValueError):
                reply.collate([pair])

    def test_batches(self):
        turns = [([3] * (20 - i), [i + 2, 1]) for i in range(19)]
        def ordered():
            return [v for _, y in reply.batches(turns) for v in y[y > 1].tolist()]
        self.assertEqual(ordered(), ordered())
        self.assertEqual(sorted(ordered()), list(range(2, 21)))

    def test_update(self):
        cfg = ref.Config.haidass(vocab=32, width=16, head_dim=4, dense_width=24,
                                 expert_width=12, experts=4, top=2, max_seq_len=128)
        net = ref.RecurrentMoE(cfg)
        opt = torch.optim.AdamW(net.parameters())
        x, y = reply.collate([([3, 4], [5, 6, 1]), ([2], [7, 1])])
        values = reply.update(net, opt, x, y, 1, 1033)
        self.assertTrue(torch.isfinite(values).all())
        self.assertGreater(values[-1].item(), 0.)
        self.assertIs(net.embed.weight, net.head.weight)
        self.assertEqual(opt.state[net.embed.weight]["step"].item(), 1)
        self.assertAlmostEqual(opt.param_groups[0]["lr"], reply.PEAK_LR / 16)


if __name__ == "__main__":
    unittest.main()
