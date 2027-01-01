import unittest
from types import SimpleNamespace

import joint
import plan


class FixedJointProgramTest(unittest.TestCase):
    def test_fixed_program_and_explicit_card_sector(self):
        machine = dict(memory=dict(rdram_total=8*1024**2), cart=dict(total=64*1024**2),
                       pi=dict(min_start_us=10), sd=dict(max_command_bytes=4096,
                       join_lead_us=0, short_skip_us=20, short_skip_sectors=512,
                       clocks={"100": dict(rate_MBps=20, fixed_us=30, jump_us=0)}))
        stages = [
            dict(op="prefix", pre_rsp=0, pre_cpu=0, blocks=[], program=[
                dict(id="prefill", resource="SD", sd_class="default", bytes=512, starts=1),
                dict(id="scan", resource="RSP", work_us=300),
                dict(id="row", resource="PI", pi_class="default", bytes=512,
                     starts=1, after=["scan"]),
            ]),
            dict(op="packet", pre_rsp=0, pre_cpu=0, blocks=[
                dict(name="weights", bytes=1024, cpu=10, rsp=40, home="card", sd_sector=100,
                     known_after="prefix"),
            ]),
        ]
        d = dict(sd_clock_mhz=100, model="fixture", stages=stages, ram_fixed=[], cart_fixed=[])
        result = joint.solve(plan, d, machine, SimpleNamespace(repeat=1, seed=(2,1,1,0), seconds=2))
        self.assertGreater(result["replay_ms"], 0.3)
        self.assertAlmostEqual(result["nominal"]["resources_ms"]["RSP"], 0.34)
        self.assertIn(result["cp_status"], ("OPTIMAL", "FEASIBLE"))
