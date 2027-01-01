import unittest

import plan


class PiIdleTest(unittest.TestCase):
    def test_queue_counters_partition_wall_time(self):
        machine = dict(memory=dict(rdram_total=8*1024**2), cart=dict(total=64*1024**2),
                       pi=dict(min_start_us=10), sd=dict(clocks={"100": dict(
                       rate_MBps=20, fixed_us=30, jump_us=0)}))
        d = dict(sd_clock_mhz=100, model="fixture", ram_fixed=[], cart_fixed=[], score_once=True, stages=[
            dict(op="packet", pre_rsp=0, pre_cpu=0, blocks=[
                dict(name="weights", bytes=512, cpu=10, rsp=40, home="cart", known_at=100.),
            ]),
        ])
        plan.configure(d, machine)
        replay = plan.run((1,1,0,"first",0), True)
        self.assertEqual(len(replay), 9)
        details = replay[5]
        self.assertAlmostEqual(details["pi_idle_ms"]["route release"], 0.1)
        self.assertAlmostEqual(details["pi_idle_ms"]["final consumer"], 0.05)
        self.assertAlmostEqual(sum(details["pi_idle_ms"].values()) + replay[1][1]["bus"],
                               details["elapsed_ms"], places=3)
