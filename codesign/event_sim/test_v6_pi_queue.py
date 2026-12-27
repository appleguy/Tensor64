"""Synthetic dependency and lease tests for PI windows."""
from dataclasses import replace
import unittest

from .test_v6_search_adapter import model
from . import v6_pi_queue as q
from . import v6_prefix_depth as depth


class Rotation(unittest.TestCase):
    def setUp(self):
        self.s = model().services["resident1"]

    def test_idle_retry_can_release_before_current_pi(self):
        d = (2,2,0,0)
        # Make the final A descriptor late. It gates both the next A read
        # and publication of B, whose scratch prefix is already retired.
        s = replace(self.s,dat=self.s.dat[:7]+(1_000_000,)+self.s.dat[8:])
        old = q.simulate(s,d,q.Policy(),detail=True)
        new = q.simulate(s,d,q.Policy(),detail=True,redispatch=True)
        band,first,n,head,ack,start,end = new["posts"][1]
        self.assertEqual((first,n,head),(8,4,8))
        self.assertGreaterEqual(ack,1424)
        self.assertLess(start,old["posts"][1][-2])
        self.assertEqual(next(hi for lo,hi,h in new["reads"] if h == 8),start)
        self.assertEqual(next(t["issue"] for t in new["pi"] if t["band"]==band),end)
        for mode,ref in ((False,old),(True,new)):
            sources = [(n*depth.PAGE,p or 0) for n,p in zip(d,depth.bases(d))]
            full = depth.s.replay(s,sources,depth.SCRATCH,redispatch=mode)
            self.assertEqual(ref["ticks"],full["count"]["wall"])
            self.assertEqual(ref["ticks"],depth.simulate(s,d,redispatch=mode)["ticks"])
            price,wrap = depth.Price(s,redispatch=mode)(d)
            self.assertEqual(wrap,0)
            self.assertEqual(price["ticks"],ref["ticks"])

    def test_reproduce_matches_two_slots_and_bound(self):
        for d in ((0,0,0,0),(4,3,0,0),(4,4,4,4),(0,1,4,2)):
            mask = 13
            lo = [q.relax(self.s,d,n)["wall"] for n in (2,3,4,112)]
            self.assertEqual(lo,sorted(lo,reverse=True))
            for split in (-1,0,4,6):
                queue = q.Window(2,"due",mask,check=128,cross=False)
                old = q.simulate(self.s,d,q.Policy(longer=True,test=128,rank_mask=mask),split=split)
                run = q.simulate(self.s,d,q.Policy(),split=split,queue=queue)
                self.assertEqual(old["ticks"],run["ticks"])
                self.assertGreaterEqual(run["ticks"],lo[0])

    def test_receivers_holes_and_release_ledger(self):
        d = (4,3,4,0)
        for slots in (2,3,4):
            queue = q.Window(slots,"large",15,gate=True,check=80)
            r = q.simulate(self.s,d,q.Policy(),queue=queue,detail=True)
            done = [set() for _ in d]
            first_unjoined = [0]*4
            cursor = 0
            for p in r["pi"]:
                rank = p["band"]//28
                self.assertGreaterEqual(p["issue"],cursor)
                cursor = p["joined"]
                self.assertGreaterEqual(p["head"],p["need"])
                self.assertEqual(p["slot"],p["band"]%slots)
                band = p["band"]%28
                start = (min(16,band)*102+max(0,band-16)*68+p["dest"]//512)
                seen = done[rank]
                covered = set(range(start,start+p["size"]//512))
                self.assertFalse(seen & covered)
                seen.update(covered)
                while first_unjoined[rank] in seen:
                    first_unjoined[rank] += 1
                self.assertEqual(first_unjoined[rank],p["ack"])
            self.assertEqual(first_unjoined,[2448]*4)
            self.assertEqual(len(r["pi"]),148)
            self.assertGreaterEqual(r["ticks"],q.relax(self.s,d,slots)["wall"])
            self.assertEqual([e[2] for e in r["posts"]],[6,3,4,2,4,6,4])

    def test_cannot_overwrite_current_slot_or_issue_past_head(self):
        class Bad:
            slots = 2
            def choose(self,bands,done,ready,i,work,gate):
                return 0,(i+2,0)
        with self.assertRaisesRegex(ValueError,"live band"):
            q.simulate(self.s,(0,0,0,0),q.Policy(),queue=Bad())
        class Blind(Bad):
            def choose(self,bands,done,ready,i,work,gate):
                return 0,(i+1,0)
        slow = replace(self.s,dat=(500000,)*40)
        with self.assertRaisesRegex(ValueError,"unobserved"):
            q.simulate(slow,(0,0,0,0),q.Policy(),queue=Blind())

# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.11.9
