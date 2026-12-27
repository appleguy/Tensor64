"""Exact event ordering through repeated unchanged hardware status reads."""
from dataclasses import replace
import unittest

from .test_v6_search_adapter import model
from .v6_cart_leases import place
from .v6_idle import idle_profile
from .v6_pi_lookahead import Policy, simulate
from .v6_pi_queue import Window
from .v6_schedule import IDLE_COUNT


class IdlePollingTest(unittest.TestCase):
    def setUp(self):
        self.s = model().services["resident1"]

    def check(self, service, depths, policy=Policy(), **kwargs):
        def run(**options):
            return simulate(service, depths, policy, **options, **kwargs)
        reference = run(detail=True, fast_idle=False)
        self.assertEqual(reference, run(detail=True, fast_idle=True))
        self.assertEqual({k: reference[k] for k in ("ticks", "jobs", "peak", "stats")}, run())
        return reference

    def test_midpoint_is_inclusive(self):
        d = (0,)*4
        for n in (0,1,17,600):
            for offset in (-1,-.5,0,.5,1):
                # With no hot bytes, every read up to job 1 is idle.
                duration = IDLE_COUNT+51+175+n*(IDLE_COUNT+51+351)-self.s.visibility
                s = replace(self.s,dat=(duration+offset, *self.s.dat[1:]))
                out = self.check(s,d,idle_poll=351,idle_extra=51)
                first = next(i for i,r in enumerate(out["reads"]) if r[2])
                self.assertEqual(first, n+int(offset>0))

    def test_slow_epoch_and_ring_splits(self):
        s = replace(self.s,dat=tuple(1800000 if i in range(22,29) else n for i,n in enumerate(self.s.dat)))
        for d in ((4,3,0,0),(3,2,0,0),(3,3,0,0),(1,0,4,2),(4,4,4,4)):
            for guard in (True,"range"):
                plan = place(d,d,10,guard=guard)
                out = self.check(s,d,Policy(longer=True,rank_mask=14,test=128),
                                 split=3,redispatch=True,placement=plan,idle_poll=156,idle_extra=649)
                self.assertGreater(out["stats"]["idle"], 1000)
                self.assertEqual(out["stats"]["polls"],len(out["reads"]))

    def test_redispatch_after_visibility(self):
        d = (2,3,0,0)
        for enabled in (True, False):
            for policy in (Policy(),Policy(longer=True,test=128),
                           Policy(rank=True,gate=True,checkpoint=512,test=128)):
                self.check(self.s,d,policy,redispatch=enabled,split=1)
        self.check(self.s,d,redispatch=True,queue=Window(3,"due",14,gate=True))

    def test_reject_negative_time(self):
        for args in (dict(idle_extra=-1),dict(idle_poll=-5)):
            with self.assertRaisesRegex(ValueError,"idle polling"):
                simulate(self.s,(0,)*4,Policy(),**args)

    def test_isolate_uninterrupted_retries(self):
        c = dict(publications=[dict(start=3625,end=5125)],gate_spans=[],
                 transfers=[],consumer_spans=[],observe_count=675,poll_spans=[])
        for clock,label in ((100,"pi"),(405,"idle"),(3420,"idle"),(7880,"idle")):
            c["poll_spans"].append(dict(reason=label,lo=clock,
                hi=clock+(195 if label=="pi" else 160),first=0,head=0,sent=3))
        info = idle_profile(c)
        self.assertEqual(info["uninterrupted"],1)
        self.assertEqual(info["idle_poll"],160)
        self.assertEqual(info["poll"],195)
        self.assertEqual(info["retry_gap"],2855)
        c["observe_count"] -= 1
        with self.assertRaisesRegex(ValueError,"incomplete"):
            idle_profile(c)


if __name__ == "__main__":
    unittest.main()
