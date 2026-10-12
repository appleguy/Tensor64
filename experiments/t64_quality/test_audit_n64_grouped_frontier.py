"""Test physically anchored but conditional grouped-model Pareto arithmetic."""
import unittest
from experiments.t64_quality.audit_n64_grouped_frontier import (
    bus_ceiling_tok_s,one_group_bytes,RDRAM_PHYSICAL,SPEED_SAFETY_FREE_RESERVE
)

class GroupedFrontierArithmetic(unittest.TestCase):
    def test_PI_bound_consistent_with_verified_11point98_MBps(self):
        for traffic,approx in ((10567680,1.133729),
                               (8982528,1.333799),(9775104,1.225653)):
            self.assertAlmostEqual(bus_ceiling_tok_s(11.98089,traffic),approx,places=5)
    def test_G3_G8_G9_one_group_bytes(self):
        for full,group in ((6340608,4227072),(5151744,3434496),(5746176,3830784)):
            self.assertEqual(one_group_bytes({"core_stream_double_buffer_bytes":full}),group)
        with self.assertRaisesRegex(ValueError,"unexpected"):
            one_group_bytes({"core_stream_double_buffer_bytes":400})
    def test_invalid_rate_fails_closed(self):
        with self.assertRaises(ValueError):
            bus_ceiling_tok_s(0,8982528)
        with self.assertRaises(ValueError):
            bus_ceiling_tok_s(11.98089,0)
    def test_projected_heap_not_complete_decoder(self):
        # A conditional algebra check, not a physical hardware certification.
        G3_GROUP=4227072
        G3_HEAP_REMAINING=2177480
        projected_g8=G3_HEAP_REMAINING+(G3_GROUP-3434496)
        projected_g9=G3_HEAP_REMAINING+(G3_GROUP-3830784)
        self.assertEqual(projected_g8,2970056)
        self.assertEqual(projected_g9,2573768)
        self.assertLess(SPEED_SAFETY_FREE_RESERVE,RDRAM_PHYSICAL)

if __name__=="__main__":unittest.main()
