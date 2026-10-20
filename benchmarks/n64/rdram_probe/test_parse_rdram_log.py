#!/usr/bin/env python3
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import parse_rdram_log as p  # noqa: E402

FIXTURE = (Path(__file__).resolve().parent / "fixtures" / "synthetic_bp1_log.txt").read_text().splitlines()


class ParseTest(unittest.TestCase):
    def test_ok(self):
        r = p.parse(FIXTURE)
        self.assertEqual(r["ri_refresh_decoded"]["multibank"], 0xF)
        self.assertEqual(r["ri_refresh_decoded"]["clean_delay"], 0x34)
        self.assertEqual(r["ri_refresh_decoded"]["dirty_delay"], 0x36)
        self.assertEqual(r["ri_refresh_decoded"]["enable"], 1)
        self.assertEqual(r["ri_refresh_decoded"]["optimize"], 1)
        self.assertEqual(r["ri_latency_field"], 0xF)
        self.assertEqual(len(r["devices"]), 2)
        d0 = r["devices"][0]
        self.assertEqual(d0["raw"]["config"], "b4190000")
        self.assertEqual(d0["swapped"]["config"], "000019b4")
        self.assertEqual(d0["device_type"]["ninth_bit"], 1)
        self.assertEqual(d0["device_type"]["col_bits_field"], 0xB)
        self.assertEqual(d0["device_type"]["bank_bits_field"], 1)
        self.assertEqual(d0["device_type"]["row_bits_field"], 9)
        self.assertEqual(d0["swapped"]["delay"], "40002418")
        self.assertEqual(d0["raw"]["ras_interval"], "101c0a04")
        self.assertEqual(r["devices"][1]["manufacturer"]["manu"], 0x0B00)
        self.assertEqual(r["patterns"][0]["tag"], "baseline")
        self.assertEqual(r["done"]["status"], "passed")

    def _bad(self, edit, msg):
        with self.assertRaises(p.LogError, msg=msg):
            p.parse(edit(list(FIXTURE)))

    def test_missing_start(self):
        self._bad(lambda L: [x for x in L if ",START," not in x], "start")

    def test_missing_done(self):
        self._bad(lambda L: [x for x in L if "RDRAM,DONE" not in x], "done")

    def test_done_failed(self):
        self._bad(lambda L: [x.replace("DONE,status=passed", "DONE,status=failed") for x in L], "failed")

    def test_ri_error_boot_sticky_ok(self):
        sticky = [x.replace("raw=00000000,defined=0,nack=0", "raw=00000007,defined=3,nack=1") for x in FIXTURE]
        r = p.parse(sticky)
        self.assertTrue(r["boot_ri_error_sticky"])

    def test_ri_error_new_after_boot(self):
        self._bad(lambda L: [x.replace("phase=after_discovery,raw=00000000,defined=0,nack=0",
                                       "phase=after_discovery,raw=00000001,defined=1,nack=1") for x in L], "ri_error")

    def test_pi_crc_fail(self):
        self._bad(lambda L: L[:-3] + ["T64RDRAM,PI_CRC_FAIL,phase=baseline,latency=0,bytes=4096,sample=0,expected=1,actual=2"] + L[-3:], "pi_crc")

    def test_order(self):
        def swap(L):
            i = next(k for k, x in enumerate(L) if ",START," in x)
            j = next(k for k, x in enumerate(L) if "RDRAM,DONE" in x)
            L[i], L[j] = L[j], L[i]
            return L
        self._bad(swap, "order")

    def test_pattern_fail(self):
        self._bad(lambda L: [x.replace("passed=1,words", "passed=0,words") for x in L], "pattern")


if __name__ == "__main__":
    unittest.main()
