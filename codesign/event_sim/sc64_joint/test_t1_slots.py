"""T1 scheduling controls use fabricated keys and the shared mixed geometry."""
import unittest

from .t1_slots import (CAPACITY, Store, calendar, commands, prepare, price,
                       requests, ATTENTION, SETUP, POST, SD)


class T1SlotTest(unittest.TestCase):
    def test_physical_pieces(self):
        for layer, n, short in ((0,1518,238),(1,1332,52)):
            self.assertEqual(commands(n),(256,)*5+(short,))
            rows = requests(layer)
            self.assertEqual([b-a for k,i,a,b in rows if k=="gate" and i==4],[17408,11008])
            self.assertEqual((len(rows),sum(b-a for _,_,a,b in rows)),(33,n*512))
            self.assertEqual(rows[1][-1], 111*512)

    def test_wrong_prefix_retired_before_reuse(self):
        before = frozenset((10,i) for i in range(CAPACITY))
        example = Store(before)
        misses = ((0,3),(0,2),(0,0),(0,5))
        after = (before-{(10,0),(10,1)}) | {(0,0),(0,3)}
        result = example.swap(before,misses,after,{(0,0):256,(0,1):256,(0,2):256})
        self.assertEqual(result["early_retained"],1)
        self.assertEqual(result["wrong_reused"],1)
        self.assertEqual(result["transit"],2)
        self.assertEqual(example.live[(0,0)],CAPACITY)
        with self.assertRaisesRegex(ValueError,"stale"):
            example.swap(before,(),after,{})

    def test_one_page_does_not_make_the_rank_ready(self):
        schedule = calendar(0,(256,256,256,0))
        self.assertEqual(schedule["demand_jobs"],21)
        self.assertEqual(schedule["pi_calls"],132)
        self.assertGreater(schedule["wait_s"],0)
        resident = calendar(0,(-1,)*4)
        self.assertEqual(resident["demand_jobs"],0)
        self.assertAlmostEqual(resident["wait_s"],0)

    def test_111_requires_a_shorter_third_prefix(self):
        ranks = ((0,0),(0,1),(0,2),(0,3))
        self.assertLess(ATTENTION-SETUP-4*POST,(3*256+111)*512/SD)
        early = prepare("first111",range(4),0,set())
        self.assertEqual(tuple(early.values()),(367,256,222))
        costs, margin = price(0,ranks,early,ranks,"first111")
        self.assertGreater(margin,0)
        self.assertEqual(costs["posted"],4)
        self.assertEqual(costs["useful_B"],845*512)
        self.assertEqual(prepare("pages",range(4),0,{ranks[1]}),{ranks[i]:256 for i in (0,2,3)})
