"""Check that physical aggregate imports leave unavailable clocks unknown."""
import unittest

from .v6_answer_price import REPORT
from .v8_native_receipts import METER, _arm, _contrast


class ReceiptImport(unittest.TestCase):
    def test_phase_and_unknowns(self):
        phase = dict.fromkeys(METER, 0)
        phase.update(ticks=11, read_ticks=3, other_ticks=8)
        run = dict(phases=dict.fromkeys(REPORT, phase), total_ticks=73,
                   choices=[], rom_zhash="fixture")
        transport = {"layout": dict(scratch=0x02000000, page=0x20000, guard=512)}
        serial = _arm("serial", run, transport)
        direct = _arm("direct", dict(run, total_ticks=81), None)
        self.assertEqual(serial["unassigned_ticks"], 7)
        self.assertEqual(serial["foreground_read_ticks"], 18)
        self.assertEqual(serial["outside_foreground_read_ticks"], 55)
        self.assertIsNone(serial["trace"])
        self.assertIsNone(serial["overlap_ticks"])
        self.assertTrue(all(v is None for v in serial["occupancy_ticks"].values()))
        self.assertEqual(serial["known_layout"]["cart_sdram_payload_ranges"][1],
                         [0x02020200, 0x0203FE00])
        self.assertIsNone(direct["known_layout"])
        self.assertEqual(_contrast(direct, serial)["wall_ticks_saved"], 8)
