import unittest
from pi_pairs import adjacent_pairs


class PairTest(unittest.TestCase):
    def test_requires_contiguity_same_landing_and_readiness(self):
        a = dict(source=80,to=0,bytes=8)
        b = dict(source=88,to=8,bytes=8)
        src = [a,b]
        criteria = dict(max_bytes=16, ready=lambda a,b:True, price_class=lambda a:0)
        self.assertEqual(list(adjacent_pairs(src,[(0,16)],**criteria)),[(a,b)])
        self.assertEqual(list(adjacent_pairs(src,[(0,8),(8,16)],**criteria)),[])
        self.assertEqual(list(adjacent_pairs(src,[(0,16)],**dict(criteria,ready=lambda a,b:False))),[])
