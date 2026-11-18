import unittest

from experiments.g2b_sft_design.retro_run.d640.tok4k8k.audit_prefix_refinement import Pair


class PairTest(unittest.TestCase):
    def test_crossing_eliminates_two_adjacent_occurrences(self):
        pair = Pair()
        pair.add(([4, 5], [0, 2, 4]), ([0, 1, 2], [0, 1, 3, 4]))
        self.assertEqual(pair.summary(), dict(parent_positions=2, missing_parent_starts=1,
                                             docs_with_crossing=1, fully_refinable_occurrences=0,
                                             refined_parent_types=0,
                                             parent_types_with_multiple_observed_expansions=0))

    def test_nesting_does_not_imply_one_expansion_per_token_type(self):
        pair = Pair()
        parent = ([4, 4], [0, 2, 4])
        pair.add(parent, ([0, 1, 0, 1], [0, 1, 2, 3, 4]))
        pair.add(parent, ([2, 0, 1], [0, 2, 3, 4]))
        self.assertEqual(pair.summary(), dict(parent_positions=4, missing_parent_starts=0,
                                             docs_with_crossing=0, fully_refinable_occurrences=4,
                                             refined_parent_types=1,
                                             parent_types_with_multiple_observed_expansions=1))
