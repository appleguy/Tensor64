import unittest

import plan
from stream import joins


class CountedSDTest(unittest.TestCase):
    def test_adjacent_sectors_form_one_command_with_both_uses(self):
        d = dict(sd_clock_mhz=100, model="fixture", ram_fixed=[], cart_fixed=[], score_once=True, stages=[
            dict(op="expert",pre_rsp=0,pre_cpu=0,blocks=[
                dict(name="first",bytes=512,cpu=0,rsp=10,home="card",sd_sector=100),
                dict(name="second",bytes=512,cpu=0,rsp=10,home="card",sd_sector=101),
            ]),
        ])
        m=dict(pi=dict(min_start_us=10),
               sd=dict(join_lead_us=50,short_skip_us=20,short_skip_sectors=512,
                       clocks={"100":dict(rate_MBps=40,fixed_us=330,jump_us=120)}))
        plan.configure(d,m)
        result=plan.run((2,2,1,"first",0),True)
        self.assertEqual(len(result[4]),1)
        self.assertEqual(result[4][0]["sector"],100)
        self.assertEqual(result[4][0]["bytes"],1024)
        self.assertEqual(len(result[4][0]["uses"]),2)

    def test_measured_deadline_requires_strict_lead(self):
        self.assertTrue(joins(100,2,100,2,49.99,100,50))
        self.assertFalse(joins(100,2,100,2,50,100,50))
        self.assertFalse(joins(100,2,100,2,50.01,100,50))
        self.assertFalse(joins(100,2,100,2,100,100,0))
