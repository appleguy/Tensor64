"""Check shared IMEM selection under live DMEM constraints."""
import unittest

from .imem_paging import Window
from .joint_homes import Page
from .sp_binding import bind, legal


class SPBinding(unittest.TestCase):
    def setUp(self):
        self.windows = [Window("slot", 2048, 2048)]
        self.pages = [Page("fast", "s0", 128, "slot", 2052),
                      Page("small", "s1", 64, "slot", 2048)]
        self.sources = {"s0": (0x80000200, 0x80000280), "s1": (0x80000400, 0x80000440)}

    def run_calls(self, calls):
        return list(bind("sp", self.windows, self.pages, self.sources, calls))

    def test_live_owner_can_change_program_and_transfer(self):
        first = {"fast": ({"tile": (0, 64)}, None)}
        both = dict(first, small=({"tile": (0, 32)}, None))
        self.assertIsNone(self.run_calls([((), first), ([(64, 80)], both)])[1]["code_dma"])
        rows = self.run_calls([((), first), (iter([(32, 48)]), both)])
        self.assertEqual(rows[1]["id"], "small")
        self.assertEqual(rows[1]["code_dma"], (0x400, 0x1800, 64))
        with self.assertRaises(ValueError):
            self.run_calls([(iter([(8, 24)]), both)])

    def test_same_code_new_payload(self):
        rows = self.run_calls([((), {"fast": ({"raw": (0, end)}, None)}) for end in (32, 64)])
        self.assertEqual([r["load"] for r in rows], [True, False])
        self.assertEqual(rows[1]["dmem"]["raw"], (0, 64))
        self.assertEqual(rows[0]["pc"], 2052)

    def test_stale_or_aliased_spans(self):
        self.sources["s1"] = (0x80000400, 0x80000448)
        with self.assertRaises(ValueError):
            self.run_calls([((), {"small": ({"tile": (0, 8)}, None)})])
        with self.assertRaises(ValueError):
            legal({"tile": (0, 32), "raw": (31, 48)})
        with self.assertRaises(ValueError):
            legal({"tile": (4090, 4100)})
