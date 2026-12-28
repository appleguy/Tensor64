"""Verify SD response timing independently against the emitted transfer plan."""
from itertools import accumulate
import unittest

from ..t1_packed import HEAD, SETUP, Lease
from .t1_card import ATTENTION, PAGE, PI, SIZE, Profile, price_wave
from .t1_stream import plan


class CardTest(unittest.TestCase):
    def setUp(self):
        self.leases = [Lease((0,i),i*PAGE,(4+5*i)*PAGE+i*8192,n)
                       for i,n in enumerate((PAGE,0,SIZE,PAGE))]
        self.fast = Profile("test",(12000,16000,15500,17000),(105,)*4)
        self.slow = Profile("worst",(31838,)*4,(135,)*4)

    def test_all_forecast_grants_precede_demand(self):
        full = price_wave(self.leases,self.fast,"both",None,3)
        lean = price_wave(self.leases,self.slow,"both",None,2)
        late = price_wave(self.leases,self.slow,"both",None,3)
        self.assertEqual((full["late"],lean["late"],late["late"]),(0,0,1))
        self.assertAlmostEqual(late["spill_s"],3*(self.slow.seconds(256)+HEAD)+SETUP-ATTENTION)
        self.assertAlmostEqual(late["elapsed_s"]-lean["elapsed_s"],late["spill_s"])

    def test_descriptor_timing_matches_explicit_commits(self):
        for mode in ("ordered","both"):
            p = plan(self.leases,mode)
            for fraction in (None,0,50,100):
                row = price_wave(self.leases,self.fast,mode,fraction,0)
                times = []
                previous = None
                for w in p.writes:
                    # Each synthetic rank occupies 1,296 contiguous source sectors.
                    key = (w.lba-7000)//1296
                    level = fraction if key==previous and fraction is not None else 100
                    times.append(self.fast.seconds(w.sectors,level))
                    previous = key
                returns = list(accumulate(times,initial=0))
                pi = 0.
                for r in p.reads:
                    pi = max(pi,returns[r.need])+r.size/PI
                self.assertAlmostEqual(pi,row["elapsed_s"])
                self.assertAlmostEqual(returns[-1],row["media_s"])
                self.assertEqual(row["joins"],0 if fraction is None else 13)

    def test_separated_native_sources(self):
        # A cold following rank must not merge with its synthetic neighbor.
        p = plan(self.leases, "both", separate_sources=True)
        eligible = sum(a.lba+a.sectors==b.lba for a,b in zip(p.writes,p.writes[1:]))
        self.assertEqual(eligible, 13)
        self.assertEqual(eligible,price_wave(self.leases,self.fast,"both",0,2)["joins"])
        self.assertEqual(sum(w.sectors for w in p.writes),1040*3+256)

    def test_no_join_at_a_forecast_boundary(self):
        row = price_wave(self.leases[0:1],self.fast,"both",50,1)
        self.assertEqual(row["joins"],4)
        self.assertAlmostEqual(row["media_s"],self.fast.seconds(256)+2*self.fast.seconds(256,50)
                               + self.fast.seconds(164,50)+self.fast.seconds(108,50))
        hit = price_wave(self.leases[2:3],self.fast,"both",0,0)
        self.assertEqual(hit["media_s"],0.)
        self.assertEqual(hit["joins"],0)
