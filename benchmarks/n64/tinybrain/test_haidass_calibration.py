"""No checkpoint required. Exercise the publisher-style direct weight call."""

import unittest
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from haidass_calibration import collect


def _lin(x, layer):
    return F.linear(x, layer.weight)


class DirectModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(2, 2, bias=False)
        self.model = SimpleNamespace(layers=[SimpleNamespace(self_attn=self)])

    def forward(self, input_ids, **_):
        x = torch.stack((input_ids.float(), input_ids.float() * 2), -1)
        return _lin(x, self.proj)


class CollectorTest(unittest.TestCase):
    def test_no_padding_or_check_rows_in_moment(self):
        direct = _lin
        model = DirectModel()
        prompts = [[1, 2], [3], [4], [5, 6, 7]]
        m, check, n = collect(model, {"proj": model.proj}, prompts, count=2)
        self.assertIs(direct, _lin)
        self.assertEqual(n, 3)
        self.assertEqual(m["proj"].tolist(), [[14, 28], [28, 56]])
        self.assertEqual(check["proj"].tolist(), [[4, 8], [5, 10], [6, 12], [7, 14]])

    def test_unused_matrix_fails_and_restores_callee(self):
        direct = _lin
        model = DirectModel()
        with self.assertRaises(ValueError):
            collect(model, {"wrong": nn.Linear(1, 1)}, [[4], [1]], count=1)
        self.assertIs(direct, _lin)


if __name__ == "__main__":
    unittest.main()

# tensor64-training-lead · Codex GPT-6 · 01a2ac1e-73f2-7923-acfc-75a2f169345a · trial-dlq.12.53.1
