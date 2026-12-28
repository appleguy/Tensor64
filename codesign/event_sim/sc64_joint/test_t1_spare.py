"""The spare page can be spent only on a previously predicted miss."""
import unittest

from ..t1_packed import HEAD, Lease, PI, SD
from .t1_card import Profile, price_wave
from .t1_spare import PAGE, SIZE, effect, price, select, split


class SpareTest(unittest.TestCase):
    def test_select_before_demand(self):
        self.assertEqual(select(2,[3,0,1,2],set()),(3,None))
        self.assertEqual(select(2,[3,0,1,2],{(2,0),(2,3)}),(2,(2,1)))
        self.assertEqual(select(2,[3,0,1,2],{(2,k) for k in range(4)}),(0,None))

    def test_admission_declines_unbacked_extension(self):
        key = (1,0)
        lease = Lease(key,0,4*PAGE,PAGE)
        profile = Profile("donor",(),())
        for live in (set(),{key}):
            state,advanced,seams = effect([lease],key,live,PAGE)
            cost = price([lease],1,state,advanced,seams,profile,PI)
            self.assertEqual(cost["waste_B"],PAGE if live else 0)
            if live:
                self.assertAlmostEqual(cost["saved_s"],-HEAD)
            else:
                self.assertAlmostEqual(cost["saved_s"],profile.seconds(256))
        with self.assertRaisesRegex(ValueError,"alias"):
            effect([lease],key,set(),0)
        self.assertEqual(effect([lease],(1,1),set(),PAGE)[0],"wrong")

    def test_all_extra_page_join_addresses(self):
        profile = Profile("donor",(),())
        for phase in range(0,PAGE,8192):
            pieces = split(phase)
            self.assertEqual(sum(e-s for b,t,s,e in pieces),SIZE)
            lease = Lease((0,0),0,4*PAGE+phase,2*PAGE)
            pi = 0.
            for b,t,s,e in pieces:
                physical = (s if s<PAGE else 2*PAGE+s-PAGE if s<2*PAGE else lease.tail+s-PAGE)
                self.assertLessEqual(physical%PAGE+e-s,PAGE)
                if e>2*PAGE:
                    end = next(k*512 for k in (768,1024,1188,1296) if k*512>=e)
                    pi = max(pi,(end-2*PAGE)/SD)
                pi += (e-s)/PI
            result = price_wave([lease],profile,"both",None,2)
            self.assertAlmostEqual(pi,result["elapsed_s"])
