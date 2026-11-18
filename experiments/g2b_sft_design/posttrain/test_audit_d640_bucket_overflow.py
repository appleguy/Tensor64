import unittest

import torch

from experiments.g2b_sft_design.posttrain.audit_d640_bucket_overflow import observed_overflow
from experiments.g2b_sft_design.templates import EOS, IGNORE


class BucketOverflowTests(unittest.TestCase):
    def test_counts_only_valid_slots_and_keeps_label_and_eos_subsets(self):
        routes = torch.tensor([[0], [0], [0], [0], [1], [1]])
        valid = torch.tensor([True, False, True, True, True, True])
        labels = torch.tensor([[IGNORE, IGNORE, EOS], [IGNORE, 22, 23]])
        self.assertEqual(observed_overflow(routes, valid, labels, 1, 2), [3, 2, 1])
        self.assertEqual(observed_overflow(routes, valid, labels, 2, 2), [1, 0, 0])

    def test_refuses_supervised_pad_and_non_top1_shape(self):
        with self.assertRaisesRegex(ValueError, "PAD input"):
            observed_overflow(torch.tensor([[0]]), torch.tensor([False]), torch.tensor([EOS]), 1, 2)
        with self.assertRaisesRegex(ValueError, "single-route"):
            observed_overflow(torch.tensor([[0, 1]]), torch.tensor([True]), torch.tensor([EOS]), 1, 2)
