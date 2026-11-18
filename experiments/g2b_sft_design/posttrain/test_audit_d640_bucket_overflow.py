from types import SimpleNamespace
import unittest

import torch

from experiments.g2b_sft_design.posttrain.audit_d640_bucket_overflow import (
    compare_traces, dispatch_shapes, observed_overflow,
)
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


    def test_trace_comparison_fails_on_route_or_logit_disagreement(self):
        baseline = dict(routes=[torch.tensor([[2], [3]])],
                        real_logits=torch.tensor([[1., 2.], [3., 4.]]),
                        label_logits=torch.tensor([[3., 4.]]))
        self.assertTrue(compare_traces(baseline, baseline)["real_logits_exact"])
        with self.assertRaisesRegex(ValueError, "routes changed"):
            compare_traces(baseline, dict(baseline, routes=[torch.tensor([[3], [2]])]))
        with self.assertRaises(AssertionError):
            compare_traces(baseline, dict(baseline, label_logits=torch.tensor([[3., 8.]])))

    def test_dispatch_tensor_elements_include_dummy_for_input_and_output(self):
        model = SimpleNamespace(cfg=SimpleNamespace(num_experts=10, d_model=640, expert_ffn_hidden=512))
        shapes = dispatch_shapes(model, 205, 26)
        self.assertEqual(shapes["capacity_matched"], dict(static_input_and_dummy=1312640,
                         gate_up=2099200, static_output_and_dummy=1312640))
        self.assertEqual(shapes["extent_default"]["gate_up"], 266240)
