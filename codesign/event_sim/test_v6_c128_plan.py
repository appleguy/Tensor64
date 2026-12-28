import unittest

from .tinybrain_v6 import LINKED_CONTEXT, footprint
from .v6_window import ATTENTION, BAND, PI_PAGE_BYTES, attention, fragments


class ConsoleCapacityTest(unittest.TestCase):
    def test_default_fp16_kv_capacity(self):
        live = footprint((8, 8, 8), 1)
        archived = footprint((8, 8, 8), 1, context=LINKED_CONTEXT)
        self.assertEqual(archived["rdram_bytes"] - live["rdram_bytes"], 3 * 1024**2)
        self.assertEqual(live["pi_bytes"], archived["pi_bytes"])

    def test_piece_cuts_with_pins_and_additional_slots(self):
        pi = dict(slope=.913, launch=74, after_length=4, join=38)
        layer_start = ATTENTION + 10 * 32 * BAND
        for rows, slots in ((32, 2), (64, 3), (128, 4)):
            parts = dict(fragments(10, tile_rows=rows))
            pin = "qkv.0.pi"
            expected = {a: n for k, pieces in parts.items() if k != pin for a, n in pieces}
            plan = attention(10, pi, host_qk=True, slots=slots, tile_rows=rows,
                             pinned=(pin,), longer_first=True)
            moves = plan["transfers"]
            self.assertEqual({p["address"]: p["size"] for p in moves}, expected)
            self.assertEqual(sum(expected.values()), BAND * 32 - BAND * rows // 64)
            self.assertTrue(min(expected) > layer_start)
            for p in moves:
                self.assertLessEqual(p["address"] % PI_PAGE_BYTES + p["size"], PI_PAGE_BYTES)
            for a, b in zip(moves, moves[1:]):
                self.assertLessEqual(a["hi"], b["lo"])
