"""Cache publication moves only across an immediately adjacent SD issue."""
import unittest

from ..v8_native_buffers import Call
from ..v8_native_rdram import Policy
from .firmware_pair import ticks
from .firmware_rdram import Occupancy, lookup, move
from .firmware_rdram_score import changes


def fixture(when,price):
    calls=[Call(i,100+i*204,204,32,16,"within",((3,100,58,40),)) for i in range(2)]
    fast=dict(publish_cache=12,fast_arm=2,pi_issue=1,pi_wait=40,fast_restore=2,tag_release=1)
    log=[]
    result=Occupancy(calls,{204:[dict(charges=dict(fast=fast))]}, {},2,0,
                     Policy(reserve=0),price=price,when=when,log=log).run()
    return result,log


class BandInterferenceTest(unittest.TestCase):
    def test_published_after_join_before_next_issue(self):
        normal,a=fixture("normal",{(204,204,ticks(15)):20})
        moved,b=fixture("long",{(204,204,ticks(3)):8})
        self.assertEqual((normal["extra_sd"],moved["extra_sd"]),(20,8))
        self.assertEqual(moved["issue_delay"],12)
        self.assertEqual(normal["io"],moved["io"])
        self.assertEqual(a[0][4:6],(0,15))
        self.assertEqual(b[0][4:6],(0,3))
        self.assertEqual(moved["work"],normal["work"])
        self.assertEqual(moved["wire"],normal["wire"])

    def test_less_occupancy_can_cost_elapsed(self):
        normal,_=fixture("normal",{(204,204,ticks(15)):20})
        moved,_=fixture("all",{(204,204,ticks(3)):15})
        self.assertLess(moved["extra_sd"],normal["extra_sd"])
        self.assertEqual(moved["io"]-normal["io"],7)
        with self.assertRaisesRegex(ValueError,"unpriced"):
            fixture("long",{})

    def test_native_tick_conversion(self):
        row=dict(args=[100,204,304,25,111,98],
                 modes={"order0":dict(delta=320),"order1":dict(delta=64)})
        self.assertEqual(lookup([row]),{(204,25,111):150,(204,25,98):30})

    def test_width_filter(self):
        self.assertFalse(move(38,"long"))
        self.assertTrue(move(157,"long"))
        self.assertFalse(move(204,"normal"))
        self.assertTrue(move(13,"all"))

    def test_no_unearned_work_credit(self):
        raw=dict(work=10,wire=2,sd_service=3,sd_commands=2,pi_commands=2,
                 sector_copy_count=2,payload_B=500,sd_occupied_s=4,
                 sd_exposed_s=2,pi_exposed_s=1,poll_s=0,exposed_s=3)
        saved=changes(raw,dict(raw,sd_occupied_s=3))
        self.assertEqual(saved["sd_occupied_s"],1)
        self.assertEqual(saved["exposed_s"],0)
        with self.assertRaisesRegex(ValueError,"work"):
            changes(raw,dict(raw,work=9))
        with self.assertRaisesRegex(ValueError,"exposure"):
            changes(raw,dict(raw,exposed_s=2))
