"""Small clock-domain and overlap checks for the issue-only model."""
import unittest

from .q8_issue_cost import exposed_change, head_delta, hot_delta, issue_count, ready_at
from .v6_rate_frontier import ms


class IssueCostTest(unittest.TestCase):
    def test_clock_domains(self):
        self.assertEqual(issue_count(40, 48), 1440)
        self.assertAlmostEqual(ms(issue_count(160, 12000)), 30.72)
        self.assertAlmostEqual(ms(issue_count(160, 27648)), 70.77888)

    def test_completion_brackets_and_nonoverlap(self):
        part = dict(len_lo=100, launch_hi=103, join_lo=150, join_hi=160, join_status=9, bytes=64)
        self.assertEqual(ready_at(part, 49.33), 160)
        part["join_status"] = 8
        self.assertEqual(ready_at(part, 49.33, probe=146), 146)
        self.assertEqual(exposed_change(155, 140, 146, 146), 6)
        self.assertEqual(exposed_change(155, 140, 156, 156), 15)

    def test_a_missed_checkpoint_moves_suffix_out_of_compute(self):
        def part(start, join, end, size):
            return dict(len_lo=start, launch_hi=start, join_lo=join, join_hi=end,
                        join_status=8, bytes=size, wait=2, launch=2)

        case = dict(probes=[dict(band=1, tile=1, lo=100, hi=110, result="hit")], bands=[
            dict(compute_hi=200, tile=dict(launches=1)),
            dict(band=1, tile=dict(launches=1), parts=[
                part(50, 102, 104, 64), part(106, 200, 200, 96)])])
        fixed = head_delta(case, 40, 49.33, retime=False)
        retimed = head_delta(case, 40, 49.33, retime=True)
        self.assertEqual(fixed["missed_checkpoints"], 1)
        self.assertLess(fixed["saved_ms"], 0)
        self.assertEqual(retimed["missed_checkpoints"], 0)
        self.assertGreater(retimed["saved_ms"], 0)

    def test_busy_carry_hides_all_compute_saving(self):
        case = dict(consumer_spans=[dict(band=0, calls=24)], transfers=[
            dict(start=100, launch_hi=103, join_lo=120, end=300, status=9, bytes=1000,
                 nested_band=0)])
        self.assertEqual(hot_delta(case, 40, 49.33), 0)


if __name__ == "__main__":
    unittest.main()
