"""Regression contract for sparse Engram v2 optimizer groups (CPU only)."""
import unittest
import torch
from torch import nn
from experiments.t64_quality.train_t64cs import param_groups, lr_at


class _MinimalEngramModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.engram = nn.Module()
        self.engram.tables = nn.ParameterList([nn.Parameter(torch.randn(3, 4)), nn.Parameter(torch.randn(5, 4))])
        self.engram.k_proj = nn.Linear(4, 4, bias=False)
        self.embedding = nn.Embedding(8, 4)
        self.core = nn.Linear(4, 4)


class EngramOptimizerContract(unittest.TestCase):
    def test_v2_tables_are_unique_zero_decay_high_lr(self):
        model = _MinimalEngramModel()
        groups = param_groups(model, 0.1, 5.0)
        owners = {id(p): i for i, g in enumerate(groups) for p in g['params']}
        self.assertEqual(sum(len(g['params']) for g in groups), len(owners))
        self.assertEqual(set(owners), {id(p) for p in model.parameters()})
        for name, p in model.named_parameters():
            if name.startswith('engram.tables.'):
                self.assertEqual(owners[id(p)], 2, name)
                self.assertEqual(groups[2]['weight_decay'], 0.0)
                self.assertEqual(groups[2]['lr_mult'], 5.0)
            elif name == 'engram.k_proj.weight':
                self.assertEqual(owners[id(p)], 0)

    def test_step_schedule_respects_multiplier(self):
        model = _MinimalEngramModel()
        groups = param_groups(model, 0.1, 5.0)
        for step in (0, 4, 10, 90):
            lr = lr_at(step, 100, 10, 0.001, 0.0001)
            for g in groups:
                g['lr'] = lr * g['lr_mult']
            self.assertAlmostEqual(groups[2]['lr'], 5 * groups[0]['lr'])


if __name__ == '__main__':
    unittest.main()
