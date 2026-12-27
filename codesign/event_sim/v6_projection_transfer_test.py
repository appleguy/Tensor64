"""Small checks for the timing transfer and hard list-capacity boundary."""
import unittest

from .v6_projection_transfer import CAPACITY, Scenario, Transfer, cutoff, list_cost, split_pages


class ProjectionTransferTest(unittest.TestCase):
    def setUp(self):
        self.calibration = Transfer(10, 63, 2, 5, 3, 4, 2, 1, 0, 3, 70, 5, 80, 3)
        self.calendar = (1, 2, 3, 4, 5, 6, 7, 8)
        self.old = dict(chooser=26, post8=8, poll=2)

    def test_split_preserves_payload_and_charges_post_sweep_spill(self):
        for leading in (False, True):
            first, rest = split_pages(CAPACITY, 1, leading)
            self.assertEqual((len(first), len(rest)), (CAPACITY, 1))
            self.assertEqual(sum(first) + sum(rest), CAPACITY)
        base = list_cost(CAPACITY, self.calibration, self.calendar, self.old, Scenario())
        split = list_cost(CAPACITY, self.calibration, self.calendar, self.old, Scenario(split=1))
        self.assertEqual(split["spills"], 1)
        self.assertGreater(split["head"], base["head"])
        self.assertGreater(split["delta"], base["delta"])

    def test_censored_prefix_uses_head_upper_bound_not_raw_edge(self):
        row = list_cost(57, self.calibration, self.calendar, self.old,
                        Scenario(censored_prefix=True, right_edge=True))
        self.assertEqual(row["media"], 77)
        self.assertEqual(row["head"], 77)
        self.assertEqual(row["retries"], 0)
        conservative = list_cost(57, self.calibration, self.calendar, self.old,
                                 Scenario(censored_prefix=True))
        self.assertEqual(conservative["retries"], 1)

    def test_zero_list_keeps_chooser_without_poll_or_post_penalty(self):
        row = list_cost(0, self.calibration, self.calendar, self.old, Scenario())
        self.assertEqual(row["new"], self.calibration.choose)
        self.assertEqual(row["post_delta"], 0)
        self.assertIsNone(row["head"])

    def test_cutoff_can_have_no_viable_rate(self):
        self.assertIsNone(cutoff(lambda _: False, 8, 16))
        self.assertAlmostEqual(cutoff(lambda rate: rate >= 12.1, 8, 16), 12.1, places=5)
