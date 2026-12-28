"""Check the proposed packed suffix without real weights or an output image."""
import unittest
from . import haidass_exact_traffic as t


class PackedHigh(unittest.TestCase):
    def test_all_signed_bytes_and_all_four_fields(self):
        for bits in (4,5,6):
            for x in range(256):
                weights=tuple(((x+63*j)%256)-128 for j in range(4))
                word,tail=t.upper_word(weights,bits)
                recovered=t.decode_hi(word,tail,bits)
                self.assertLess(word,65536)
                self.assertLess(tail,1<<(4*(bits-4)))
                k=8-bits
                for u,w in zip(recovered,weights):
                    self.assertEqual((u<<k)-128+(w&((1<<k)-1)),w)
                    self.assertEqual(u-(1<<(bits-1)),w>>k)

    def test_lane_side_plane_and_interval(self):
        act=(-2047,2047,0,19)
        for bits in (4,5,6):
            k=8-bits
            low=(2**k-1)*sum(min(0,a) for a in act)
            high=(2**k-1)*sum(max(0,a) for a in act)
            rows=[(-128,127,x,-x) for x in (0,1,63,127)]
            side=[t.upper_word(w,bits)[1] for w in rows]
            width=4*(bits-4)
            packed=sum(value<<(r*width) for r,value in enumerate(side))
            for r,w in enumerate(rows):
                u=t.decode_hi(t.upper_word(w,bits)[0],(packed>>(r*width))&((1<<width)-1),bits)
                base=(sum(a*y for a,y in zip(act,u))<<k)-128*sum(act)
                exact=sum(a*y for a,y in zip(act,w))
                self.assertLessEqual(base+low,exact)
                self.assertLessEqual(exact,base+high)

    def test_ring_and_tied_embedding(self):
        for bits in (4,5,6):
            w=t.workspace(bits,7359216)
            ledger=t.high_leases(w,7359216)
            self.assertEqual(len(ledger),278)
            self.assertEqual(sum(n for v in ledger for _,_,n in v),278*w["high"])
            self.assertEqual(w["low"]+w["row"]*t.LEFT,t.CART+t.BAND*t.N)
            self.assertGreaterEqual(w["unused"],25088)
            for token in (0,1279,1280,1312,27179,36863):
                pi=t.lookup(w,token)
                self.assertLessEqual(len(pi),20)
                self.assertTrue(all(p%t.PAGE+n<=t.PAGE for p,n in pi))
                n=528 if token<t.FIRST else 256*bits+16+w["row"]
                self.assertEqual(sum(size for p,size in pi),n)

    def test_misaligned_live_band_rejected(self):
        with self.assertRaisesRegex(ValueError,"ring footprint"):
            t.workspace(6,7247600)

    def test_candidate_bands_cannot_cross_a_decision(self):
        for b in (4,5,6):
            w=t.workspace(b,7359216)
            packets=t.packets(w,[(t.FIRST+126,7)])
            self.assertEqual([packets[k][0] for k in (10,11)],[2,5])
            self.assertEqual(sum(size for _,pieces in packets.values() for _,size in pieces),7*w["row"])
            for start,count in ((1279,1),(36863,2)):
                with self.assertRaises(ValueError):
                    t.packets(w,[(start,count)])

    def test_budget_excludes_prefix_and_includes_last_score(self):
        w=t.workspace(6,7359216)
        wave=dict(w=43000,inv=120,submit=95,start=200,f=7000)
        profile=dict(opening=555000,probe=61,issue=88,drain=9514,waves=[wave]*8,clear=13)
        base=dict(wall=17900000,entry=555000,sample=37500,wired=17100000)
        curve=[[16384,15119,15038],[65536,60116,60038]]
        def run(cuts,kind="online_band",cost=t.Price()):
            work=t.make_work(w,cuts,curve,kind)
            return t.schedule(w,work,profile,base,t.gather(w,curve),cost,details=True)
        empty=run([])
        last=run([(36863,1)])
        twice=run([],"two_pass")
        self.assertEqual(empty["waves"],279)
        self.assertEqual(empty["fold"],278*wave["f"]+profile["drain"])
        self.assertEqual(empty["probes"],277*4*profile["probe"])
        self.assertEqual(empty["unpack"],278*12288)
        self.assertEqual(empty["guard"],t.LEFT*16)
        self.assertEqual(empty["trace"][0][0],9)
        self.assertEqual(empty["trace"][-1][4],0)
        self.assertEqual(last["wall"]-empty["wall"],last["exposed_refine"])
        self.assertGreater(last["exposed_refine"],last["refine"])
        self.assertGreater(twice["wall"],empty["wall"])
        self.assertGreater(run([],cost=t.Price(unpack=1.5))["wall"],empty["wall"])
        self.assertEqual(sum(length for _,length in t.spread(111,False)),111)


if __name__=="__main__":
    unittest.main()

# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.279
