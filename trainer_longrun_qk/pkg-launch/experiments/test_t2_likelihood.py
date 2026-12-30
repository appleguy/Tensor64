"""CPU checks for the packed input and stock likelihood interface."""
import unittest

import torch

from experiments import t2_likelihood as scorer


class RunningSum(torch.nn.Module):
    """Small stateful stand-in that exposes missing resets or misplaced padding."""

    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(16384, 1)
        self.embed.weight.data.fill_(1)
        self.leak = False

    def forward(self, ids, pos, cu, longest):
        self.last = (ids, pos, cu, longest)
        lengths = cu.diff().tolist()
        if self.leak:
            lengths = [ids.numel()]
        return torch.cat([x.cumsum(1) for x in ids.split(lengths, 1)], 1).float().unsqueeze(-1)


class TestPacked(unittest.TestCase):
    def setUp(self):
        self.model = RunningSum()
        self.lm = scorer.T2LM(self.model, None, device="cpu", context=512, batch_size=4)

    def test_local_positions_independent_state_and_live_logits(self):
        y = self.lm._logits([[2, 6], [9], [8, 4, 2]])
        ids, pos, cu, longest = self.model.last
        self.assertEqual(ids.tolist(), [[2, 6, 9, 8, 4, 2]])
        self.assertEqual(pos.tolist(), [[0, 1, 0, 0, 1, 2]])
        self.assertEqual(cu.dtype, torch.int32)
        self.assertEqual(cu.tolist(), [0, 2, 3, 6])
        self.assertEqual(longest, 3)
        self.assertEqual(y[:, :, 0].tolist(), [[2, 8, 0], [9, 0, 0], [8, 12, 14]])

    def test_reset_diagnostic_detects_leakage(self):
        self.assertTrue(all(d["max_abs"] == 0 for d in scorer.check_resets(self.lm)))
        self.model.leak = True
        with self.assertRaises(AssertionError):
            scorer.check_resets(self.lm)

    def test_stock_clipping_and_empty_context(self):
        out = self.lm._loglikelihood_tokens([(None, [], [4]), (None, [9]*513, [2, 3])])
        self.assertEqual(len(out), 2)
        ids, pos, cu, longest = self.model.last
        self.assertEqual(ids[0, 0].item(), 1)
        self.assertEqual(cu.tolist(), [0, 1, 513])
        self.assertEqual(longest, 512)
        self.assertEqual(self.lm.counts, dict(choices=2, clipped=1, removed_tokens=2, overflow=0))
