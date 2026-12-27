"""Physical and predicted leases share identity and half-open event ordering."""
import unittest

from .buffer_replay import LiveBuffer, peak_live, rdram_buffers
from .buffer_search import Lease, Option, optimize
from .test_band_events import example


class ReplayTests(unittest.TestCase):
    def test_early_carry_reserves_a_second_rdram_destination(self):
        for kind in ("observed", "modeled"):
            case = example(kind)
            if kind == "observed":
                case["bands"][1]["ram"] = 0x80400000
            buffers = rdram_buffers(case)
            self.assertEqual(buffers[1].address, case["bands"][1].get("ram"))
            self.assertEqual(buffers[1].slot, 1)
            self.assertEqual(peak_live(buffers)["rdram"], (2, 7, buffers))
            option = Option(kind, case["wall"], tuple(b.lease for b in buffers))
            with self.assertRaisesRegex(ValueError, "no feasible"):
                optimize([[option]], {"rdram": 1})
            self.assertEqual(optimize([[option]], {"rdram": 2}).cost, 24)

    def test_same_tick_reuse_and_independent_pools(self):
        a = LiveBuffer("a", Lease("cart", 0, 7), 0)
        b = LiveBuffer("b", Lease("cart", 7, 12), 0)
        c = LiveBuffer("c", Lease("rdram", 2, 9, 2), 0)
        self.assertEqual(peak_live([a, b, c]),
                         {"cart": (1, 0, (a,)), "rdram": (2, 2, (c,))})

    def test_resident_input_needs_its_own_start(self):
        case = example()
        case["bands"][0]["pi"] = []
        with self.assertRaisesRegex(ValueError, "explicit lifetime"):
            rdram_buffers(case)
