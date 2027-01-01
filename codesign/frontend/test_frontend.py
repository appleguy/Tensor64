"""Run: python -m unittest test_frontend   (from this folder, in the trial's venv)."""
import unittest

import torch
from egglog import EGraph
from torch import nn

import frontend as f
import rewrites as r


class Two(nn.Module):
    def __init__(self, same, spelling="rsqrt"):
        super().__init__()
        self.a, self.b = f.Blocks(64, 64, "a", "Q4_K"), f.Blocks(64, 64, "b", "Q4_K")
        self.gain = nn.Parameter(torch.ones(64))
        self.same, self.spelling = same, spelling

    def forward(self, x, y):
        power = x.pow(2).mean(-1, keepdim=True) + 1e-5
        n = self.gain * (x * torch.rsqrt(power)) if self.spelling == "rsqrt" else self.gain * (x / torch.sqrt(power))
        return self.a(n) + self.b(n if self.same else y) + torch.cos(x)


def graph(module):
    with torch.no_grad():
        program = torch.export.export(module, (torch.randn(1, 64), torch.randn(1, 64)), strict=False)
    egraph, (matrices, angles, out) = EGraph(), r.terms(program, "t", {"Q4_K": "q8 blocks"})
    egraph.let("out", out[0])
    egraph.run(r.rules * 12)
    return egraph, r.report(egraph, matrices, angles), angles


class Rules(unittest.TestCase):
    def test_equal_inputs_share_one_code(self):
        self.assertEqual(graph(Two(True))[1]["coded inputs"], 1)

    def test_different_inputs_do_not_share(self):
        self.assertEqual(graph(Two(False))[1]["coded inputs"], 2)

    def test_fused_form_is_added_not_substituted(self):
        self.assertEqual(graph(Two(True))[1]["codes with a fused-norm form"], 1)
        self.assertEqual(graph(Two(False))[1]["codes with a fused-norm form"], 1)    # Only the normalized one.

    def test_uncoded_form_stays_open(self):
        self.assertEqual(graph(Two(True))[1]["matrices keeping both forms"], 2)

    def test_cosine_of_data_is_not_position_only(self):
        self.assertEqual(graph(Two(True))[1]["of them position only"], 0)

    def test_another_spelling_of_the_norm_is_missed(self):    # The limit of structural rules, recorded.
        self.assertEqual(graph(Two(True, "divide"))[1]["codes with a fused-norm form"], 0)


if __name__ == "__main__":
    unittest.main()
