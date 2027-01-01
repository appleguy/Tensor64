import unittest

import joint
import plan


MACHINE = dict(memory=dict(rdram_total=8*1024**2), cart=dict(total=64*1024**2),
               pi=dict(min_start_us=10),
               sd=dict(clocks={"100": dict(rate_MBps=20, fixed_us=30, jump_us=0)}))
WORK = dict(sd_clock_mhz=100, stages=[dict(op="body", pre_cpu=0, pre_rsp=0, blocks=[
    dict(name="weight", pool="weight", bytes=512, cpu=0, rsp=1000)])],
    pool=[dict(name="weight", bytes=512, uses=1)], ram_fixed=[], cart_fixed=[])


def layout(space):
    return dict(schema="ground.layout.v1",
                windows=dict(ram=[[0x80000400, 0x80800000]],
                             cart=[[0x10000000, 0x14000000]]),
                landing=dict(blocks=[0x80000400], stride=512, fit=512,
                             alignment=16, queue_depth=None),
                pages=[], fixed=[], leases=[],
                homes=[dict(object="weight", space=space, bytes=512,
                            address=0x80000600 if space=="ram" else 0x10000000)])


def prompt(cpu, wall):
    return [dict(id="cpu", resource="CPU", work_us=cpu),
            dict(id="rsp", resource="RSP", work_us=wall)]


class JointReplyTest(unittest.TestCase):
    def test_layout_is_shared_and_prefixes_have_their_own_score(self):
        variants = [dict(name=space, layout=layout(space), choice=(1,1,0,"first",1))
                    for space in ("ram","cart")]
        cases = [dict(name=str(length), prompt_tokens=length, routes=[{}]*3,
                      mandatory_prompt=[dict(resource="RSP", work_ns=450_000)],
                      prompts=dict(ram=prompt(20, 520), cart=prompt(10, 500)))
                 for length in (14,22)]
        short = joint.solve_replies(plan, WORK, MACHINE, cases, variants, [1])
        self.assertEqual(short["layout"]["name"], "cart")
        long = joint.solve_replies(plan, WORK, MACHINE, cases, variants, [1,4])
        self.assertEqual(long["layout"]["name"], "ram")
        self.assertEqual(len(long["layout"]["rows"]), 4)
        self.assertAlmostEqual(long["bound_ms"], 1.95)
        self.assertAlmostEqual(long["layout"]["rows"][1]["later_ms"], 3)
        self.assertAlmostEqual(long["layout"]["rows"][1]["cpu_ms"], .020)

    def test_equal_wall_prefers_low_cpu(self):
        variants = [dict(name=name, layout=layout("ram"), choice=(1,1,0,"first",1))
                    for name in ("busy","cheap")]
        case = dict(name="equal", prompt_tokens=1, routes=[], mandatory_prompt=[],
                    prompts=dict(busy=prompt(200,500),cheap=prompt(100,500)))
        out = joint.solve_replies(plan, WORK, MACHINE, [case], variants, [1])
        self.assertEqual(out["layout"]["name"], "cheap")
