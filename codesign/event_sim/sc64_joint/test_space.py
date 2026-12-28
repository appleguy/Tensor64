"""Small fabricated log cases for the offline placement and capacity readers."""
import unittest

from . import capacity, pinpaths
from .space_evidence import hierarchy, paths, placements


class TestSpace(unittest.TestCase):
    def test_skip_is_not_a_failure_or_completion(self):
        p = placements("""5_3 * 0 0.012 0 0.1 0 0:05 Completed
5_8 0 -0.030 3 0.1 0 15 Completed
5_9 - - - - - 29 Skipped""")
        self.assertEqual(p[0]["setup_ns"], 0.012)
        self.assertTrue(p[0]["selected"])
        self.assertFalse(p[1]["selected"])
        self.assertEqual(p[2], {"name": "5_9", "skipped": True})
        with self.assertRaises(ValueError):
            placements("5_3 0 0.012 0 0.1 0 01:20 Completed")

    def test_maxdelay_counted_once(self):
        pattern = ('Preference: MAXDELAY FROM PORT "n64_pi_read" TO PORT '
                   '"n64_pi_ad[3]" 15.000000 ns ;\n'
                   'Passed: The following path meets requirements by {}ns\n')
        self.assertEqual(paths(pattern.format(4.2) + pattern.format(2.1)),
                         {"n64_pi_read": {"n64_pi_ad[3]": 10.8}})

    def test_hierarchy_keeps_fractional_shares(self):
        sample = """Report for cell foo
   Instance path: top/foo
       SLIC 16.25 5.0
       EBR 3 8.1
SUB MODULES
       SLIC 2 1.0"""
        self.assertEqual(hierarchy(sample)["top/foo"], {"SLIC": 16.25, "EBR": 3})

    def test_enable_is_not_output_data(self):
        sample = """  CLOCK_TO_OUT PORT "sd_dat[0]" CLKNET "clk"
Report:    6.000ns delay U to sd_dat[0]

   Name Fanout Delay
REG_DEL --- 1.000 X
ROUTE 4 2.000 from to PADDT inst/sd_dat_oe
TDTS_DEL --- 3.000 to sd_dat[0]
        --------
  CLOCK_TO_OUT PORT "sd_dat[0]" CLKNET "clk"
Report:    3.000ns delay V to sd_dat[0]

   Name Fanout Delay
C2OUT_DEL --- 0.400 X
ROUTE 1 0.200 from to IOLDO sd_dat_out0
OP0PAD_DEL --- 2.400 to sd_dat[0]
        --------"""
        a, b = pinpaths.parse(sample)
        self.assertEqual((a["function"], a["launch"], a["route_ns"]), ("enable", "sd_dat_oe", 2.0))
        self.assertEqual((b["function"], b["launch"], b["route_ns"]), ("data", "sd_dat_out0", 0.2))
        with self.assertRaises(ValueError):
            pinpaths.parse(sample.replace("TDTS_DEL", "MYSTERY_DEL"))

    def test_short_recorder_and_address_holes(self):
        edits = capacity.edits("decode-short")
        text = "\r\n".join(a.replace("\n", "\r\n") for a, _ in edits["mcu/mcu_top.sv"])
        result = capacity.modify("mcu_top.sv", text, "decode-short")
        self.assertEqual(result.count("read_select[REG_"), 33)
        self.assertNotIn("read_select[REG_SAVE_COUNT]", result)
        self.assertIn("parallel_case", result)
        self.assertIn("n64/n64_profiler.sv", edits)
        self.assertNotIn("n64/n64_profiler.sv", capacity.edits("quiet-short"))
        self.assertEqual(capacity.edits("stock"), {})
        with self.assertRaises(ValueError):
            capacity.modify("mcu_top.sv", text + text, "decode-short")
