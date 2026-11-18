import unittest

from experiments.g2b_sft_design.posttrain.plan_d640_prompt_replay import audit_split, frames
from experiments.g2b_sft_design.posttrain.test_audit_d640_packed_prompt_context import document
from experiments.g2b_sft_design.templates import IGNORE


class ReplayTests(unittest.TestCase):
    def test_overlong_coordinates_replay_prompt_and_disjoint_supervision(self):
        fs = list(frames(16, 5, 8, 2))
        self.assertEqual(fs[1].coords, (0, 1, 2, 3, 4, 6, 7, 8))
        self.assertEqual(fs[1].first_new, 8)
        self.assertEqual([i for f in fs for i in f.coords if i >= f.first_new], list(range(16)))

    def test_exact_labels_and_no_fabricated_eos(self):
        a = document("a", [11], [21] * 9, IGNORE)
        b = document("b", [12], [22] * 9)
        out = audit_split([a, b], 8, 2)
        self.assertEqual(out["verified_labels"], 19)
        self.assertEqual(out["verified_eos"], 1)
        self.assertGreater(out["labels_with_discontinuous_response_context"], 0)

    def test_infeasible_suffix_is_not_counted_as_covered(self):
        a = document("a", [11, 12, 13], [21] * 9)
        out = audit_split([a], 8, 2)
        self.assertEqual(out["infeasible_eos"], 1)
        self.assertEqual(out["infeasible_labels"], 10)
        self.assertEqual(out["verified_labels"], 0)
