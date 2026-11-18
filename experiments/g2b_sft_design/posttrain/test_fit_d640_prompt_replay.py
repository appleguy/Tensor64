from itertools import combinations_with_replacement
import unittest

from experiments.g2b_sft_design.posttrain.fit_d640_prompt_replay import (
    best_fit_decreasing, summarize,
)


def slow_fit(lengths, seq):
    bins = []
    for length in sorted(lengths, reverse=True):
        free, i = min(((free, i) for i, free in enumerate(bins) if free >= length),
                      default=(seq, len(bins)))
        if i == len(bins):
            bins.append(free)
        bins[i] -= length
    return len(bins)


class ReplayFitTests(unittest.TestCase):
    def test_best_fit_matches_reference_exhaustively_on_small_geometries(self):
        for k in range(7):
            for lengths in combinations_with_replacement(range(1, 9), k):
                counts = best_fit_decreasing(lengths, 8)
                # Tie order can change the segment histogram, not the multiset
                # of remaining capacities in best fit.
                self.assertEqual(sum(counts.values()), slow_fit(lengths, 8))
                self.assertEqual(sum(n*c for n, c in counts.items()), k)

    def test_bucket_and_bin_padding_and_join_counts(self):
        out = summarize([8, 5, 3, 1, 1], 8, (2, 4, 8))
        self.assertEqual(out["used_positions"], 18)
        self.assertEqual(out["ideal_window_count_lower_bound"], 3)
        self.assertEqual(out["segmented_windows"], 3)
        self.assertEqual(out["segmented_positions"], 24)
        self.assertEqual(out["isolated_bucket_positions"], 24)
        self.assertEqual(out["separate_fixed_positions"], 40)
        self.assertEqual(out["joins_requiring_reset"], 2)
        self.assertEqual(out["segmented_window_segment_histogram"], {1: 1, 2: 2})

    def test_reject_bad_length(self):
        for length in (0, -1, 9):
            with self.subTest(length=length), self.assertRaisesRegex(ValueError, "frame length"):
                summarize([length], 8, (2, 4, 8))
