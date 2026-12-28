"""Exercise forecast drop, incorrect guesses and late useful supply."""
import unittest

from ..t1_packed import Lease
from ..test_t1_natural import tape
from .t1_card import Profile
from .t1_third import HEAD, PAGE, PI, SIZE, compare_waves, observe_waves, score, summarize


class ThirdTest(unittest.TestCase):
    def setUp(self):
        readers = [Lease((0,i),i*PAGE,(4+i*5)*PAGE,n)
                   for i,n in enumerate((PAGE,PAGE,0,SIZE))]
        self.two = (tuple(readers),2)
        readers[2] = readers[2]._replace(ready_B=PAGE)
        self.three = (tuple(readers),3)
        self.profile = Profile("slow",(31838,)*4,(135,)*4)

    def test_useful_and_wasted_holds(self):
        a = {("a","later:1"):(PAGE,0.,[self.two])}
        for useful in (0,1):
            b = {("a","later:1"):(PAGE,(1-useful)*HEAD,[self.three if useful else (self.two[0],3)])}
            meta,rows = score(a,b,[("trial",self.profile,PI)])
            result = summarize(rows["trial","a"])
            self.assertEqual((result["posted"],result["useful"]),(1,useful))
            self.assertAlmostEqual(result["spill_s"],-meta["trial"]["three_margin_s"])
            if useful:
                self.assertGreater(result["mean_save_s"],0)
            else:
                self.assertAlmostEqual(result["mean_save_s"],-result["spill_s"]-HEAD)
                self.assertEqual(result["waste_B"],PAGE)

    def test_never_release_a_changed_rank_or_extra_page(self):
        self.assertEqual(compare_waves(self.two,self.three),(1,1))
        with self.assertRaisesRegex(ValueError,"benefit"):
            compare_waves(self.two,(self.three[0],2))
        with self.assertRaisesRegex(ValueError,"changed physical"):
            compare_waves(self.two,(tuple(reversed(self.three[0])),3))

    def test_same_tape_limit(self):
        d,h = tape(("b01",2,3,"lf"))
        # The current four experts are new, the first three are forecast.
        for i in range(2):
            r = [list(range(4+4*i,8+4*i)) for _ in range(12)]
            d["cases"][0]["routes"][2+i] = r
            h["cases"][0]["forecasts"][i] = r
        small,large = [observe_waves(d,h,48,"q4-head",n) for n in (2,3)]
        _, rows = score(small,large,[("trial",self.profile,PI)])
        self.assertEqual(rows["trial","b01"]["posted"],24)
        self.assertEqual(rows["trial","b01"]["useful"],24)
        for key in small:
            self.assertAlmostEqual(small[key][1],large[key][1])
            for before,after in zip(small[key][2],large[key][2],strict=True):
                self.assertEqual(compare_waves(before,after),(1,1))
        # The allocator also permits a fourth slot. It has different
        # geometry and is outside this matched two-vs-three comparison.
        four=observe_waves(d,h,48,"q4-head",4)
        self.assertEqual(large.keys(),four.keys())
        with self.assertRaisesRegex(ValueError,"must be in"):
            observe_waves(d,h,48,"q4-head",5)
