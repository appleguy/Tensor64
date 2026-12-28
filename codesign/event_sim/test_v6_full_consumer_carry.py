import unittest

from .v6_full_consumer_carry import available, choose_indivisible, flow


class FullConsumerCarryTest(unittest.TestCase):
    def test_two_slots_avoid_displacement_one_window_at_a_time(self):
        windows = {0: [(0, 1, 3), (1, 2, 10)], 1: [(1, 2, 9), (2, 2, 4)]}
        value, path = choose_indivisible(windows)
        self.assertEqual(value, 14)
        self.assertEqual(path, ((0, 1), (1, 2)))

    def test_divisible_relaxation_can_use_two_pieces_in_one_window(self):
        self.assertEqual(flow([5, 5], {0: 8}, [(0, 0), (1, 0)]), 8)
        value, _ = choose_indivisible({0: [(0, 1, 5), (1, 1, 5)]})
        self.assertEqual(value, 5)

    def test_cross_rank_retains_observed_head_and_source_ownership(self):
        layer = {"first_demand": 63, "head_reads": [{"end": 9, "head": 64}]}
        piece = {"required_head": 64, "rank": 1, "cart_owner": "scratch"}
        self.assertFalse(available(layer, 27, 9, piece))
        self.assertTrue(available(layer, 28, 9, piece))
        piece["cart_owner"] = "prefix"
        self.assertFalse(available(layer, 27, 8, piece))
        self.assertTrue(available(layer, 27, 9, piece))
