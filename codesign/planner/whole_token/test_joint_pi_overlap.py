import unittest
from types import SimpleNamespace

from geometry import PlacementError
from io_program import run_program
from reply import priced_copying


class ReplyOverlapTest(unittest.TestCase):
    def test_only_times_that_cross_a_scheduled_copy_lose_service(self):
        jobs = [dict(id="copy", resource="RSP", work_us=100, copy_spans=[[20,70]]),
                dict(id="read", resource="PI", bytes=100, starts=1, pi_class="p",
                     overlap_class="probe", copying_from=["copy"])]
        machine = dict(pi_overlap=dict(probe=dict(source="fixture",
                                                  samples=[[100,100,125]])))
        pi = lambda key: SimpleNamespace(rate_MBps=1, fixed_us=0, handover_us=0)
        result = run_program(priced_copying(jobs,machine),pi)
        self.assertAlmostEqual(result[0], 110.)
        self.assertAlmostEqual(result[1]["PI"], 110.)
        result = run_program(priced_copying([jobs[0],dict(jobs[1],after=["copy"])],machine),pi)
        self.assertAlmostEqual(result[1]["PI"], 100.)
        with self.assertRaises(PlacementError):
            priced_copying(jobs,{})

    def test_card_setup_has_no_bank_contention(self):
        pi_job = dict(id="read", resource="PI", bytes=120, starts=1, pi_class="p",
                      cart_address=0)
        card = dict(id="card", resource="SD", bytes=512, starts=1, sd_class="s",
                    bank_class="probe", bank_pi_from=["read"], cart_address=0)
        machine = dict(sd_bank_overlap=dict(probe=dict(source="fixture", bank_mask=3<<24, idle_us_sector=100,
                                                       same_us_sector=200, other_us_sector=100)))
        pi = lambda key: SimpleNamespace(rate_MBps=1, fixed_us=0, handover_us=0)
        sd = lambda key: SimpleNamespace(rate_MBps=5.12, fixed_us=100, jump_us=0)
        result = run_program(priced_copying([pi_job,card],machine),pi,sd_price=sd)
        self.assertAlmostEqual(result[1]["SD"], 210.)
        other = dict(card,cart_address=1<<24)
        result = run_program(priced_copying([pi_job,other],machine),pi,sd_price=sd)
        self.assertAlmostEqual(result[1]["SD"], 200.)
