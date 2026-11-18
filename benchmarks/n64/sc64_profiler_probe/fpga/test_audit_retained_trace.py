from decimal import Decimal
import unittest

from audit_retained_trace import parse_route

TEST_LPF = {"pi_read": Decimal("0.931")}
TRACE = """Lattice TRACE Report - Setup, Version Diamond
Preference: FREQUENCY NET "clk" 100.000000 MHz ;
            200 items scored, 0 timing errors detected.
Preference: MAXDELAY NET "pi_read" 0.931000 ns ;
            1 item scored, 1 timing error detected.
Warning:   1.247ns is the maximum delay for this preference.
FREQUENCY NET "clk" 100.000000 MHz ;    |  100.000 MHz|   100.150 MHz|  10 *
Lattice TRACE Report - Hold, Version Diamond
Timing errors: 1 (setup), 0 (hold)
"""
PAR = "   SLICE           3318/3432         96% used"


class RetainedTraceTest(unittest.TestCase):
    def test_net_setup_error_is_not_recategorized_as_internal_clock(self):
        got = parse_route(TRACE, PAR, TEST_LPF)
        self.assertEqual((got["clk_setup"], got["setup_total"], got["other_setup"]), (0, 1, 0))
        self.assertEqual(got["net_violations_ns"], {"pi_read": 0.316})
        self.assertFalse(got["timing_pass"])
        self.assertFalse(got["ten_percent_slice_headroom"])

    def test_clean_net_but_not_area(self):
        trace = TRACE.replace("1 timing error detected.", "0 timing errors detected.")
        trace = trace.replace("1.247ns", "0.900ns").replace("1 (setup)", "0 (setup)")
        got = parse_route(trace, PAR, TEST_LPF)
        self.assertTrue(got["timing_pass"])
        self.assertFalse(got["ten_percent_slice_headroom"])

    def test_no_missing_or_changed_budget(self):
        with self.assertRaises(ValueError):
            parse_route(TRACE, PAR, {**TEST_LPF, "si": Decimal("2")})
        with self.assertRaises(ValueError):
            parse_route(TRACE.replace("0.931000", "1.300000"), PAR, TEST_LPF)
        with self.assertRaises(ValueError):
            parse_route(TRACE.replace("1 item scored", "0 items scored"), PAR, TEST_LPF)

    def test_no_torn_hold_or_invalid_aggregate(self):
        with self.assertRaises(ValueError):
            parse_route(TRACE.split("Lattice TRACE Report - Hold")[0], PAR, TEST_LPF)
        with self.assertRaises(ValueError):
            parse_route(TRACE.replace("1 (setup)", "0 (setup)"), PAR, TEST_LPF)


if __name__ == "__main__":
    unittest.main()
