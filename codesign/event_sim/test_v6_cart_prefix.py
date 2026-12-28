"""Constructed cart intervals, readiness and cumulative crossover cases."""
from unittest import TestCase

from .v6_cache_pins import rebind
from .v6_cart_prefix import addresses, bind_members, crossing, series
from .v6_schedule import MS, PI_PAGE_BYTES, prefix_memory


class Placement(TestCase):
    def setUp(self):
        self.maps = {"occupied_extents":[[0x19e7400,0x2527400]]}

    def test_62_retains_transient_owners(self):
        plan = addresses(self.maps,62)
        self.assertEqual(len(plan["pins"]),69+62)
        self.assertEqual(plan["pins"][69],0x2540000)
        self.assertEqual(plan["pins"][-1]+PI_PAGE_BYTES,0x2d00000)
        self.assertEqual(plan["early"],list(range(0x3700000,0x3800000,PI_PAGE_BYTES)))
        with self.assertRaises(ValueError):
            addresses(self.maps,63)
        for invalid in ([0x2d00000],[0x2540010],[0x2540000]*2,[0x02000000],[0x3800000]):
            with self.subTest(address=invalid), self.assertRaises(ValueError):
                prefix_memory(self.maps["occupied_extents"], invalid)

    def test_seam_rebind_last_only(self):
        seam = {"occupied_extents":[[0x19e7000,0x2520000],[0x2d00000,0x2d07000]]}
        plan = addresses(seam,63)
        self.assertEqual(plan["pins"][:-1],addresses(self.maps,62)["pins"])
        rows = [[i//24,i%24,p,2448*i] for i,p in enumerate(plan["pins"])]
        rows[-1][2] = 0x2d00000
        with self.assertRaises(ValueError):
            bind_members(plan,rows)
        addr = bind_members(plan,rows,seam=True)
        self.assertEqual(addr[5,11],0x2520000)
        rows[-1][-1] += 1
        with self.assertRaises(ValueError):
            bind_members(plan,rows,seam=True)

    def test_first_demand_uses_advanced_head(self):
        keys = [1,2,3,4]
        old = [[0,1,[[keys,[1]*4,0]]*12]]
        new = [[0,1,[[keys,[0,1,3,2],55,[[i,0] for i in range(8)]]]*12]]
        tapes, changes = rebind(old,new,62)
        self.assertEqual(tapes[0][2][0][-1],61)
        self.assertEqual(changes["depth_changes"],12)
        self.assertEqual(changes["phase_changes"],12)

    def test_crossing_may_reverse(self):
        self.assertEqual(crossing([-3,0,-1,2]),(2,4))
        self.assertEqual(crossing([-3,-2]),(None,None))
        self.assertEqual(crossing([1,0,-3]),(1,None))
        seq=series([[0,1],[0,2],[1,1]],[2,7,3],[6,5],[54,38])
        self.assertEqual(seq["folds"][0]["cumulative_count"],[-4,3])
        self.assertEqual(seq["folds"][0]["first_generated"],3)
        self.assertIsNone(seq["folds"][1]["first"])
        self.assertAlmostEqual(seq["paid_ms"],MS/3)
        with self.assertRaises(ValueError):
            series([[0,1]],[0],[0],[127])

# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.22.33
