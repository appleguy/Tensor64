"""Boundary cases for the retained-list projection reprice."""
import unittest

from .image_c_sd_gate import IDLE_COUNT
from .v6_projection_overlap import (
    POLL, VISIBLE, Scenario, Sweep, handoff, repeated_media, summarize,
)


class ProjectionOverlapTest(unittest.TestCase):
    def test_uses_only_intersecting_pi_brackets(self):
        sweep = Sweep(1000, ((0, 200), (400, 700), (900, 950)), 995)
        result = handoff(sweep, 350, 1, Scenario(pressure=.10, starts_late=100))
        self.assertEqual(result["projection"], 15)
        self.assertEqual(result["handoff_extra"], 0)

    def test_head_samples_at_poll_start_and_charges_empty_reads(self):
        sweep = Sweep(1000, ((0, 900),), 990)
        on_time = handoff(sweep, 1000-VISIBLE, 1, Scenario())
        late = handoff(sweep, 1001-VISIBLE, 1, Scenario())
        self.assertEqual(on_time["observed"], 1000+POLL)
        self.assertEqual(late["retries"], 1)
        self.assertEqual(late["successful_poll"], 1000+POLL+IDLE_COUNT)
        self.assertEqual(late["extra"], POLL+IDLE_COUNT)

    def test_deferred_post_is_already_paid_and_cannot_overlap(self):
        sweep = Sweep(1000, ((0, 900),), 990)
        scenario = Scenario(pressure=.5, guard=10, defer_publication=True)
        a = handoff(sweep, 5000, 8, scenario, post_ticks=110)
        b = handoff(sweep, 5000, 8, scenario, post_ticks=510)
        self.assertEqual(a["projection"], 0)
        self.assertEqual(a["publication"], 1110)
        self.assertEqual(a["first_poll"], 1120)
        self.assertEqual(b["observed"]-a["observed"], 400)
        self.assertEqual(a["extra"], b["extra"])

    def test_repeat_keeps_partial_calendar_and_empty_ring_slot(self):
        clock = (10, 24, 40, 52, 63, 79, 90, 104)
        self.assertEqual(repeated_media(clock, 57), 7*104+10)
        self.assertEqual(repeated_media(clock, 63), 7*104+90)
        self.assertEqual(repeated_media(clock, 0), 0)
        with self.assertRaisesRegex(ValueError, "empty ring entry"):
            repeated_media(clock, 64)

    def test_terminal_traffic_enters_paired_wall_once(self):
        steps = [dict(fold=4, step=21, reads=1, terminal=2, gain=100)]
        costs = dict.fromkeys((1, 2, 63), dict(extra=12, retries=1))
        pair = summarize(steps, costs, dict(fold=4, step=21, jobs=1), [500])
        self.assertEqual(pair["late_lists"], 2)
        self.assertAlmostEqual(pair["mean_gain_ms"], 76/46875)
        self.assertAlmostEqual(pair["mean_depth4_vs_fixed4_ms"], 476/46875)


if __name__ == "__main__":
    unittest.main()
