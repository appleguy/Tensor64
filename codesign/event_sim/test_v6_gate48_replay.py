import unittest

from .v6_broad_experts import NativeClock
from .v6_gate48_replay import Calibration, physical_clocks, select_probe
from .v6_pi_lookahead import Gate48Probe


class BaseClock:
    def carry(self, band, size):
        return 10, 15, 99, 40


class Gate48ReplayTest(unittest.TestCase):
    def test_ratio_uses_native_offer_without_recording_a_carry(self):
        timing = NativeClock(BaseClock(), [
            dict(idle=25636, work_delta=300, bytes=28416) for _ in range(112)])
        clock = Gate48Probe(428, 55, 60, 36, 1826, first_work=17720)
        plan = Calibration(clock, (17720, 22384))
        actual = select_probe((), 11, plan, timing)
        self.assertEqual(actual.first_work, 25636*17720//22384)
        self.assertEqual(timing.unmatched_carries, 0)
        absolute = Calibration(clock, absolute_first=True)
        self.assertEqual(select_probe((), 11, absolute, timing), clock)
        self.assertIsNone(select_probe((), 10, plan, timing))

    def test_physical_steady_pairs_and_no_hit_rule(self):
        clock = dict(probe=428, suffix_to_len=55, suffix_lead=60, suffix_join=36,
                     segment=1826, first_work=17720)
        receipt = dict(evidence="MEASURED-PHYS", target="v6-gate48", hz=46_875_000,
                       plan=dict(cut=48, rows=64, cols=768, prefix=17408, suffix=11008),
                       metrics=dict(steady_hits=3), clocks=dict(nominal=clock, cautious=clock),
                       details=dict(fees=[], cases=[]))
        for index, (first, whole) in enumerate(((1, 2), (7, 10), (3, 4), (4, 5))):
            receipt["details"]["fees"].append(dict(ids=[index], included=bool(index),
                                                    first_work=first))
            receipt["details"]["cases"].append(dict(id=index, stamp=dict(work_start=2,
                                                                        work_end=2+whole)))
        data = physical_clocks(receipt)
        self.assertEqual(data["nominal_ratio"].first_ratio, (3, 4))
        self.assertEqual(data["cautious_ratio"].first_ratio, (7, 10))
        self.assertTrue(data["nominal_absolute"].absolute_first)
        receipt["metrics"]["steady_hits"] = 0
        self.assertEqual(physical_clocks(receipt), {})
