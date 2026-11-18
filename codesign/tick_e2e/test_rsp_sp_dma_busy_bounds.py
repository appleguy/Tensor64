from dataclasses import replace
from fractions import Fraction
import unittest

from .rsp_sp_dma_busy_bounds import Capture, DP_MODULUS as MOD, bound


def decode(c, **kw):
    args = dict(dp_per_cpu_upper=Fraction(4, 3), clock_slack_dp=2,
                isolated_request=True, ordered_terminal_idle=True)
    return bound(c, **(args | kw))


class BusyBoundTest(unittest.TestCase):
    def test_wrap_and_unsampled_busy(self):
        c = Capture(MOD - 3, MOD - 2, 3, 4, 5, 6)
        yes = decode(c)
        no = decode(replace(c, last_busy_before=None))
        self.assertEqual((yes["completion_after_issue_lower_dp"],
                          yes["completion_after_issue_upper_dp"]), (5, 8))
        self.assertEqual((no["completion_after_issue_lower_dp"],
                          no["completion_after_issue_upper_dp"]), (0, 8))
        self.assertFalse(yes["certificate_valid"])
        self.assertIsNone(yes["sp_dma_device_exclusive_dp"])

    def test_reject_ambiguous_or_unproven(self):
        c = Capture(10, 11, 14, 16, 17, 6)
        for changes, args in (
            (dict(cpu_count_envelope=MOD), {}),
            (dict(cpu_count_envelope=2), {}),
            (dict(idle_before=13), {}),
            (dict(issue_after=MOD), {}),
            (dict(last_busy_before=True), {}),
            ({}, dict(isolated_request=False)),
            ({}, dict(ordered_terminal_idle=False)),
        ):
            with self.subTest(changes=changes, args=args), self.assertRaises(ValueError):
                decode(replace(c, **changes), **args)

    def test_exhaustive_integer_events_inside_stamp_apertures(self):
        # Actual issue and actual status observations may occur anywhere within
        # their respective apertures. An ordered idle sampled at t is an upper
        # bound on completion, not evidence completion happened at t.
        for ia in range(4):
            for b in range(ia, 5):
                for ib in range(b, 6):
                    for stop in range(ib, 8):
                        for seen in (None, b):
                            r = decode(Capture(0, ia, seen, ib, stop, 16))
                            for issue in range(ia + 1):
                                for busy in range(b, ib + 1):
                                    for idle in range(ib, stop + 1):
                                        earliest = issue if seen is None else max(issue, busy)
                                        for completion in range(earliest, idle + 1):
                                            self.assertLessEqual(r["completion_after_issue_lower_dp"],
                                                                 completion - issue)
                                            self.assertGreaterEqual(r["completion_after_issue_upper_dp"],
                                                                    completion - issue)
