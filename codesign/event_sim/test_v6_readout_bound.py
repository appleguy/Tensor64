import unittest

from .v6_readout_bound import calendar, guarded_slots, marginal, strip_delta


class ReadoutBound(unittest.TestCase):
    def test_strip_matches_only_full_successor_and_exposes_pi(self):
        rows=[dict(bytes=n,lead=100,work=90) for n in (65520,65520,45360)]
        self.assertEqual(strip_delta(rows,100,0,10)["net"],0)
        self.assertEqual(strip_delta(rows,95,0,10)["net"],10)
        self.assertEqual(strip_delta(rows,50,0,10)["net"],20)
        self.assertEqual(strip_delta(rows,100,0,-5)["net"],-10)
        self.assertEqual(strip_delta(rows,95,5,10)["net"],20)

    def test_launch_moved_once(self):
        self.assertEqual(marginal(59_980,27_890), 27_890)
        self.assertEqual(marginal(59_980,67_922,extra_cpu=250), 59_730)

    def test_slow_first_and_cost_can_erase_gain(self):
        self.assertEqual(marginal(59_980,67_922,130_000), -2_098)
        self.assertEqual(marginal(100,25,extra_cpu=30), -5)

    def test_existing_guarded_parity(self):
        slots = guarded_slots()
        self.assertEqual(slots["spans"][1],(0x620000,0x633b80))
        self.assertEqual(slots["payload_start"][0],0x600040)
        self.assertEqual(slots["old_hot_overlap_bytes"],31_616)

    def test_unjoined_expert_blocks_candidate(self):
        t = {"readout_start": 100, "hz": 1, "layers": [{"layer": 11}],
             "spans": [[5,96,["pi"],"L11 PI"],
                       [96,97,["cpu"],"L11 PI join · ACK"],
                       [80,90,["consumer"],"L11 terminal"],
                       [90,100,["cpu"],"L11 combine"]]}
        with self.assertRaisesRegex(ValueError,"unproved terminal window"):
            calendar(t)
