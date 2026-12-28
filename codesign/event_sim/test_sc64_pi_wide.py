"""Check geometric classification independently of the PI timing effects."""
import unittest
from . import sc64_pi_wide as wide


class Scanout(unittest.TestCase):
    def test_frame_boundary(self):
        self.assertAlmostEqual(wide.SEAM,256.9)
        self.assertEqual(wide.occupancy(1,2,194,240)["scan"], "same")
        self.assertEqual(wide.occupancy(1,3,194,240)["scan"], "other")
        self.assertEqual(wide.occupancy(1,2,260,302)["scan"], "other")
        self.assertEqual(wide.occupancy(1,3,260,302)["scan"], "same")
        self.assertEqual(wide.occupancy(0,2,240,268)["scan"], "same")
        self.assertEqual(wide.occupancy(2,2,240,268)["scan"], "other")
        self.assertEqual(wide.occupancy(0,3,46,88)["scan"], "other")

    def test_crossing_and_guard(self):
        row=wide.occupancy(1,2,240,280)
        self.assertEqual(row["scan"],"edge")
        self.assertAlmostEqual(row["shared"],16.9/40)
        self.assertAlmostEqual(row["shared"]+wide.occupancy(1,3,240,280)["shared"],1)
        self.assertEqual(wide.occupancy(1,2,244,256)["scan"],"edge")
        self.assertEqual(wide.occupancy(1,2,244,256,0)["scan"],"same")

    def test_wrapped_blank_and_long_edge(self):
        self.assertEqual(wide.occupancy(1,2,516,30)["scan"],"blank")
        self.assertEqual(wide.occupancy(1,2,4,26)["scan"],"blank")
        row=wide.occupancy(1,2,506,42)
        self.assertEqual(row["scan"],"edge")
        self.assertAlmostEqual(row["active"],10/62)
        self.assertAlmostEqual(row["shared"],5/62)
        for hi in (420,204,526):
            with self.assertRaises(ValueError):
                wide.occupancy(1,3,420,hi)
