import unittest

import plan


class HandoverTest(unittest.TestCase):
    def test_stopped_and_beside_work(self):
        kind = dict(bytes=512, cpu_us=0, rsp_cycles=6250,
                    handover=dict(stopped_us=10, beside_us=20))
        desc = dict(sd_clock_mhz=100, stages=[dict(op="jobs", phase="expert", pre_cpu=0, pre_rsp=0, blocks=[
            dict(name=name, kind="tile", home="cart") for name in ("a", "b")
        ])], packet_kinds={"tile": kind}, ram_fixed=[], cart_fixed=[])
        machine = dict(rsp=dict(clock_mhz=62.5), pi=dict(min_start_us=0),
                       sd=dict(clocks={"100": dict(rate_MBps=20, fixed_us=30, jump_us=0)}))
        plan.configure(desc, machine)
        _, result, _, _, _, _, _, _, uses = plan.run((2, 1, 0, "first", 0), True)
        self.assertAlmostEqual(uses[1]["first"] - uses[0]["last"], 10)
        self.assertEqual(result[1]["expert_ms"], 0.22)
        self.assertEqual(result[1]["cpu"], 0.1)  # 60 us rounded once for the public counter
        kind["cpu_us"] = 5
        with self.assertRaisesRegex(ValueError, "replace inline"):
            plan.configure(desc, machine)
