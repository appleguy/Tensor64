"""Signed sampler, seen-prefix and selection divergence checks."""
import unittest
import numpy as np
from kv_prefix_t75 import sampler_winner,compare_selections
from kv_c_compare import first_mismatch

class PrefixTest(unittest.TestCase):
    def test_signed_history_and_ties(self):
        q=np.full(16384,-100,np.int32);q[5]=130;q[6]=100
        seen=np.zeros(2048,np.uint8);seen[5>>3]|=1<<(5&7)
        self.assertEqual(sampler_winner(q,seen,[5]),5) # both score 13000; lower ID wins
        q[6]=101;self.assertEqual(sampler_winner(q,seen,[5]),6)
        q[:]=-100;q[5]=-99;q[6]=-99
        self.assertEqual(sampler_winner(q,seen,[5]),6) # negative seen score is penalized
    def test_history_and_geometry_fail_closed(self):
        q=np.zeros(16384,np.int32);seen=np.zeros(2048,np.uint8)
        with self.assertRaisesRegex(ValueError,'history'):sampler_winner(q,seen,[3])
        with self.assertRaisesRegex(ValueError,'geometry'):sampler_winner(q[:1],seen,[3])
        with self.assertRaisesRegex(ValueError,'geometry'):sampler_winner(q,seen,[16384])
    def test_selection_and_route_divergences(self):
        rows={'host_c':12,'ordinary_hybrid':12,'identity_hybrid':12,'kv_only_hybrid':13}
        self.assertEqual(compare_selections(rows),'kv_only_hybrid')
        rows['ordinary_hybrid']=14;self.assertEqual(compare_selections(rows),'ordinary_hybrid')
        routes={k:np.zeros((2,10),np.int64) for k in ('c','ordinary','identity','enabled')};routes['enabled'][1,3]=1
        self.assertEqual(first_mismatch([1,2],[1,2],routes)['position'],1)

if __name__=='__main__':unittest.main()
