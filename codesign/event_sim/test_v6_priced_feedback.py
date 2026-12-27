import unittest

from .buffer_feedback import Budget, Price
from .v6_priced_feedback import BENCH, charges, fit, select


class PriceControl(unittest.TestCase):
    def test_miss_must_pay_for_the_skipped_slot(self):
        self.assertEqual(BENCH.after(Budget(8),7,65536),Budget(8))
        # A long wait raises a strike, not an immediate cut.
        state = BENCH.after(Budget(8),7,65537)
        self.assertEqual(state,Budget(8,0,1))
        self.assertEqual(BENCH.after(state,7,24026),Budget(8))
        self.assertEqual(BENCH.after(state,8,0),Budget(8))
        self.assertEqual(BENCH.after(state,6,147456),Budget(7))
        self.assertEqual(BENCH.after(state,6,147457),Budget(6))
        self.assertEqual(BENCH.after(state,7,999999),Budget(7))
        self.assertEqual(BENCH.after(Budget(6),0,999999),Budget(6))

    def test_probe_and_marginal_seventh(self):
        s = Budget(6)
        for i in range(3):
            s = BENCH.after(s,6,0)
            self.assertEqual(s,Budget(6,i+1))
        s = BENCH.after(s,6,0)
        self.assertEqual(s,Budget(7,0,1))
        self.assertEqual(BENCH.after(s,6,81921),Budget(6))
        self.assertEqual(BENCH.after(s,6,81920),Budget(7))
        self.assertEqual(BENCH.after(s,7,0),Budget(7,1))
        self.assertEqual(Price(8,(0,5),4,2).after(Budget(7,3),7,0),Budget(8))

    def test_no_future_decision_inputs(self):
        menu = [dict(windows=[[None]*6+[dict(ready=min(ready,n),
                drain=0 if ready>=n else 150000) for n in (6,7,8)]]) for ready in (8,7,6)]
        self.assertEqual(select(BENCH,(2,2,0,0,0,0,1),menu,layers=1),
                         ((8,),(8,),(6,),(6,),(6,),(6,),(7,)))
        self.assertEqual(select(BENCH,(2,0,2),menu,layers=1),((8,),(8,),(8,)))
        with self.assertRaises(ValueError):
            select(BENCH,(1,),menu,layers=2)

    def test_integer_thresholds_and_bounds(self):
        prices = dict(prefix=[100,87,59],host={"table128":list(range(9))})
        self.assertEqual(charges({(2,1,0):1,(2,2,2):1},prices),(0,13,19))
        self.assertEqual(charges({(0,1,2):1},prices),(0,0,0))
        for args in ((0,()),(2,(0,1,2)),(4,(1,2)),(3,(0,2,1)),(4,(0,1.5))):
            with self.assertRaises(ValueError):
                Price(*args)
        for args in ((Budget(5),4,1),(Budget(8),9,0),(Budget(8),8,1),(Budget(7),6,-1)):
            with self.assertRaises(ValueError):
                BENCH.after(*args)

    def test_outer_hold_is_never_used_to_fit(self):
        class Example:
            prompts = range(3)
            def fold(self,j,pins,exclude):
                assert exclude==1 and j!=1
                row = dict(slates={"table128":list(range(8))},keys=[0,1,2,3])
                return dict(steps=[dict(layers=[row])])
        self.assertEqual(fit(Example(),1,[0]),{(80,53,26):2})


if __name__=="__main__":
    unittest.main()

# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.11.4
