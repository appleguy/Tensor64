"""Descriptor, ownership and transfer invariants on synthetic inputs."""
from dataclasses import replace
import unittest

from . import v6_media_layout as m
from .test_v6_event_cost import synthetic_clock
from .test_v6_search_adapter import model
from .v6_pi_lookahead import geometry, Policy, simulate
from .v6_schedule import BANDS, BUNDLE, PAGE, SECTOR


class MediaLayouts(unittest.TestCase):
    def setUp(self):
        self.s = model().services["resident1"]
        self.t = synthetic_clock()

    def test_whole_band_observations(self):
        for name in m.VARIANTS:
            for d in range(5):
                jobs = m.commands(d,name)
                self.assertEqual(sum(jobs),BUNDLE-d*PAGE)
                self.assertTrue(all(0<n<=PAGE for n in jobs))
                self.assertEqual(sum(jobs[:-4])+d*PAGE,1424)
                v = (d,)*4
                desc = (jobs,)*4
                starts,bands = geometry(v,None,desc)
                for i,(head,parts) in enumerate(bands):
                    offset = sum(p[1] for p in parts)//SECTOR+parts[0][3]
                    if offset<=d*PAGE:
                        self.assertEqual(head,0)
                    else:
                        k = head-starts[i//BANDS]
                        self.assertLess(d*PAGE+sum(jobs[:k-1]),offset)
                        self.assertGreaterEqual(d*PAGE+sum(jobs[:k]),offset)
                p = m.repartition(v,desc)
                for j,g in enumerate(p.releases[1:]):
                    self.assertEqual(g.head,starts[j//2+1]-(0 if j%2 else 4))
                    self.assertEqual(sum(jobs[g.first:g.first+g.jobs]),g.claim.size)

    def test_range_unchanged_on_unmodified_cuts(self):
        for v in ((4,3,4,1),(0,0,0,0),(4,4,4,4),(3,2,2,2)):
            for split in (-1,0,5):
                ref = simulate(self.s,**m.event.task(v,14,"range",split),timing=self.t,detail=True)
                run = m.layer(self.s,self.t,v,14,m.CONTROL,split,detail=True)
                for key in ("jobs","posts","pi","reads","timeline","ticks"):
                    self.assertEqual(run[key],ref[key])

    def test_commands_preserve_joins_and_all_bytes(self):
        v = (1,4,0,2)
        for name in m.VARIANTS:
            arms = m.fixed(name)
            cmd = m.remap(v,arms)
            r = m.layer(self.s,self.t,v,15,arms,detail=True)
            self.assertEqual(r["jobs"],sum(map(len,cmd)))
            self.assertEqual(sum(p["size"] for p in r["pi"]),BUNDLE*SECTOR*4)
            self.assertTrue(all(p["head"]>=p["need"] for p in r["pi"]))
            self.assertTrue(all(post[4]>=(2448 if i%2==0 else 1424)
                                for i,post in enumerate(r["posts"]) if i))
            self.assertEqual(r["ticks"],sum(r["stats"].get(k,0) for k in m.event.FEATURES))
            for prior,p in zip(r["pi"],r["pi"][1:]):
                if p["overlap"]=="high":
                    self.assertEqual(prior["ack"],p["ack"])
            elapsed = m.prices(self.s,v,arms)
            self.assertEqual(r["stats"]["raw_dat"],sum(elapsed.dat))
            nominal = m.prices(self.s,v,m.CONTROL)
            self.assertEqual(sum(elapsed.dat)-sum(nominal.dat),15600*(len(elapsed.dat)-len(nominal.dat)))

    def test_reject_bad_descriptors_and_foreign_prices(self):
        v = (0,)*4
        for wrong in ((256,)*9+(144,), (144,257,255)+(256,)*7, (144,)+(256,)*8):
            with self.assertRaises(ValueError):
                m.repartition(v,(wrong,)*4)
        for d in (-1,5,1.1,True):
            with self.assertRaises(ValueError):
                m.commands(d,"k144")
        with self.assertRaisesRegex(ValueError,"one pair"):
            simulate(self.s,v,Policy(),commands=m.remap(v,m.fixed("exact_first")))
        with self.assertRaisesRegex(ValueError,"owns"):
            simulate(self.s,**m.event.task(v,0,"range"),commands=m.remap(v,m.CONTROL))

    def test_price_and_ring(self):
        self.assertEqual(m.publication_split(56,[8,1]),-1)
        self.assertEqual(m.publication_split(56,[4,5,2]),1)
        v = (1,2,3,0)
        self.assertEqual(m.split_table(v,m.CONTROL)[0],34)
        self.assertEqual(m.split_table(v,m.fixed("exact_first"))[0],38)
        self.assertEqual(m.publication_clock(self.t,v,m.remap(v,m.CONTROL)),self.t)
        extra = m.publication_clock(self.t,v,m.remap(v,m.fixed("exact_first")))
        self.assertEqual(extra.post(0,10)-self.t.post(0,9),m.HOST_DELTA[0])

    def test_transport_reserves_wire_but_preserves_logical_ack(self):
        v = (2,4,1,3)
        task = m.event.task(v,15,"range")
        timing = replace(self.t,wire={52224:47000,26112:23500},intercepts=(60000,)*112,
                         count_per_byte=.02)
        control = simulate(self.s,**task,timing=timing,detail=True)
        identity = simulate(self.s,**task,timing=timing,detail=True,transport=lambda i,o,n:n)
        self.assertEqual(control["timeline"],identity["timeline"])
        pieces = []
        def packed(i,o,n):
            pieces.append((i,o,n))
            return n//2
        trial = simulate(self.s,**task,timing=timing,detail=True,transport=packed)
        self.assertEqual(sum(p["wire_bytes"] for p in trial["pi"]),2*BUNDLE*SECTOR)
        self.assertEqual(len(pieces),len(trial["pi"]))
        for rank in range(4):
            self.assertEqual(sum(n for i,o,n in pieces if i//BANDS==rank),BUNDLE*SECTOR)
            self.assertEqual(max(p["ack"] for p in trial["pi"] if p["band"]//BANDS==rank),BUNDLE)
        self.assertTrue(any(p["wire_bytes"]==26112 and p["finish"]-p["issue"]==23500
                            for p in trial["pi"]))
        self.assertTrue(any(k=="carry" and keys[1]==26112 and keys[4]==60522
                            for k,keys,_,_ in trial["timeline"]))
        for n in (0,-1,True,1.2):
            with self.assertRaisesRegex(ValueError,"positive PI"):
                simulate(self.s,**task,transport=lambda *_:n)

    def test_resident_keeps_full_logical_order_and_sd(self):
        task = m.event.task((4,3,1,2),15,"range")
        timing = replace(self.t,intercepts=(60800,)*112,count_per_byte=.02)
        control = simulate(self.s,**task,timing=timing,detail=True)
        miss = simulate(self.s,**task,timing=timing,detail=True,resident=lambda *_:False)
        self.assertEqual(miss["timeline"],control["timeline"])
        row = simulate(self.s,**task,timing=timing,detail=True,
                       resident=lambda i,o,n: o+n//512<=256,transport=lambda i,o,n:n//2)
        self.assertEqual(row["jobs"],control["jobs"])
        self.assertEqual(row["stats"]["resident_bytes"],4*65536)
        self.assertEqual(sum(x["wire_bytes"] for x in row["pi"]),2*(BUNDLE-PAGE)*512)
        self.assertTrue(all(x["head"]>=x["need"] for x in row["pi"]))
        self.assertTrue(all(not p["wire_bytes"] for p in row["pi"] if p["resident"]))
        self.assertEqual(row["ticks"],sum(row["stats"].get(k,0) for k in m.event.FEATURES))
        with self.assertRaisesRegex(ValueError,"residency"):
            simulate(self.s,**task,timing=timing,resident=lambda *_:42)
        with self.assertRaisesRegex(ValueError,"event clock"):
            simulate(self.s,**task,resident=lambda *_:False)

    def test_extent_layouts(self):
        for layout in m.SOURCES:
            intervals = sorted((start,start+hi-lo) for pieces in m.sources(layout).values()
                               for lo,hi,start in pieces)
            self.assertEqual(intervals[0][0],0)
            self.assertEqual(intervals[-1][1],m.LAYERS*m.KEYS*BUNDLE)
            self.assertTrue(all(a[1]==b[0] for a,b in zip(intervals,intervals[1:])))
            for d in range(5):
                e,r = m.file_stream((3,2,1,7),[(3,p) for p in range(4)],11,(d,)*4,layout)
                self.assertEqual(len(r),40-4*d)
                self.assertEqual(sum(n for a,n in r),4*(BUNDLE-PAGE*d))
                self.assertEqual(sum(n for a,n in e),4*PAGE)
        with self.assertRaises(ValueError):
            m.sector(m.sources("stripe")[0,0],144,256)
        self.assertEqual(m.marking([(3840,256),(4096,256),(5000,256),(70,256)],0),
                         (False,False,False,True))

    def test_cap_includes_prompt_and_first_answer(self):
        data = dict(routes=[[0,i] for i in range(1,111)],
                    outside={"r":range(110)},half={"r":[0]*110})
        idx,short = m.subpopulation(data,[[27,110]])
        self.assertEqual(idx,list(range(100)))
        self.assertEqual(short["routes"][-1],[0,100])
        self.assertEqual(short["outside"]["r"][-1],99)


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.17
