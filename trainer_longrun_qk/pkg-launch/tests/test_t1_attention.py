"""Causal and segmented references for the standalone T1 attention probe."""
import unittest

import torch
from torch.nn import functional as F
from experiments.t1_attention import layout, sdpa, trial


class PackedAttention(unittest.TestCase):
    def test_resets_and_gqa_backward(self):
        torch.manual_seed(19)
        inputs = tuple(torch.randn(2, 8, h, 4, dtype=torch.float64, requires_grad=True) for h in (6, 2, 2))
        grad = torch.randn_like(inputs[0])
        for rows in ([[8], [8]], [[1, 3, 4], [6, 1, 1]], [[8], [4, 4]]):
            plan = layout(rows, 8, "cpu")
            expected = [0]
            chunks = []
            for i, row in enumerate(rows):
                start = 0
                for n in row:
                    q, k, v = (x[i, start:start+n].transpose(0, 1) for x in inputs)
                    y = F.scaled_dot_product_attention(q, k.repeat_interleave(3, 0),
                                                       v.repeat_interleave(3, 0), is_causal=True)
                    chunks.append(y.transpose(0, 1))
                    start += n
                    expected.append(expected[-1] + n)
            self.assertEqual(plan[1].tolist(), expected)
            self.assertEqual(plan[1].dtype, torch.int32)
            self.assertEqual(plan[2], max(map(max, rows)))
            ref = torch.cat(chunks).reshape_as(grad)
            got = trial(sdpa, inputs, grad, plan)
            torch.testing.assert_close(got, (ref.detach(), *torch.autograd.grad(ref, inputs, grad)))

    def test_invalid_width(self):
        for rows in ([], [[2, 0]], [[1]], [[1, 1], [3]]):
            with self.assertRaises(ValueError):
                layout(rows, 2, "cpu")
