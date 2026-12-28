"""Small edited records from the matched payload fixture."""
import unittest

from .firmware_pi import BUS, check_bus, parse
from .replay_score import records


def bus(text):
    row, = records("FW_BUS,"+text, "FW_BUS", BUS)
    return row


class FirmwarePITest(unittest.TestCase):
    def test_native_uses_one_page_per_8k_bram_dma(self):
        job = dict(case=77, offset=32, pi=107720, seen=4096)
        row = bus("77,32,0,5,12,15,2,1,28,0,107720,0,-1,4096")
        check_bus(row, "d", job, 28)
        for key, value in (("pages",16), ("offset",0), ("pause",0), ("low",31), ("lat",64)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_bus(dict(row, **{key:value}), "d", job, 28)

    def test_fast_charges_controls_outside_wait(self):
        row = bus("2,0,2,40,0,15,0,1,0,798,907,798,6,256")
        job = dict(case=2, offset=0, pi=2503, seen=256)
        check_bus(row, "f", job, 0)
        with self.assertRaisesRegex(ValueError, "unobserved"):
            check_bus(dict(row, low=31), "f", job, 0)
        with self.assertRaisesRegex(ValueError, "accounting"):
            check_bus(dict(row, exit=0), "f", job, 0)
        with self.assertRaisesRegex(ValueError, "duration"):
            check_bus(dict(row, span=910, exit=795), "f", job, 0)

    def test_boot_and_fast_cannot_be_substituted(self):
        row = bus("4,0,1,64,18,7,3,1,0,0,9548,0,-1,256")
        job = dict(case=4, offset=0, pi=9548, seen=256)
        check_bus(row, "s", job, 0)
        with self.assertRaisesRegex(ValueError, "profile"):
            check_bus(row, "f", job, 0)
        with self.assertRaisesRegex(ValueError, "native"):
            parse("", dict(timing_usable=False), 0)
