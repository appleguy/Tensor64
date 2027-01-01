import unittest

import plan


class PacketKindsTest(unittest.TestCase):
    def test_counted_kinds_match_inline_work(self):
        typed = dict(sd_clock_mhz=100, stages=[dict(op="work", pre_cpu=0, pre_rsp=0, blocks=[
            dict(name="a", home="cart", kind="tile", count=2),
            dict(name="b", home="cart", kind="other"),
        ])], ram_fixed=[], cart_fixed=[], packet_kinds={
            "tile": dict(bytes=512, cpu_us=3, rsp_cycles=625),
            "other": dict(bytes=1024, cpu_us=1, rsp_cycles=3125),
        })
        machine = dict(rsp=dict(clock_mhz=62.5), pi=dict(min_start_us=10),
                       sd=dict(clocks={"100": dict(rate_MBps=20, fixed_us=30, jump_us=0)}))
        plan.configure(typed, machine)
        actual = plan.run((2, 1, 0, "first", 0), True)
        inline = dict(typed)
        inline.pop("packet_kinds")
        inline["stages"] = [dict(typed["stages"][0], blocks=[
            dict(name="a", home="cart", bytes=1024, cpu=6, rsp=20),
            dict(name="b", home="cart", bytes=1024, cpu=1, rsp=50),
        ])]
        plan.configure(inline, machine)
        self.assertEqual(actual, plan.run((2, 1, 0, "first", 0), True))
        self.assertNotIn("bytes", typed["stages"][0]["blocks"][0])
        typed["stages"][0]["blocks"][0]["bytes"] = 1024
        with self.assertRaisesRegex(ValueError, "already specifies"):
            plan.configure(typed, machine)
