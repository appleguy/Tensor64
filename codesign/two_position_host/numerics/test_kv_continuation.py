"""Tests for independent history and divergence gates."""
import unittest
import numpy as np
from kv_continuation import advance_histories,sampler_winner
from kv_c_compare import first_mismatch

class ContinuationTest(unittest.TestCase):
    def histories(self):return {k:[] for k in ('c','ordinary','identity','enabled')}
    def test_separate_histories_track_each_committed_winner(self):
        h=self.histories()
        for token in (2044,130):advance_histories(h,{k:token for k in h})
        self.assertTrue(all(x==[2044,130] for x in h.values()))
        self.assertEqual(len({id(x) for x in h.values()}),4)
    def test_divergence_never_commits(self):
        h=self.histories();s={k:5 for k in h};s['enabled']=6
        with self.assertRaisesRegex(ValueError,'selection divergence'):advance_histories(h,s)
        self.assertTrue(all(not x for x in h.values()))
        h['enabled'].append(6)
        with self.assertRaisesRegex(ValueError,'history mismatch'):advance_histories(h,{k:5 for k in h})
        self.assertEqual(h['ordinary'],[])
    def test_route_at_generated_position(self):
        routes={k:np.zeros((10,10),np.int64) for k in self.histories()};routes['enabled'][8,2]=1
        mismatch=first_mismatch(list(range(10)),list(range(10)),routes)
        self.assertEqual((mismatch['position'],mismatch['layer'],mismatch['path']),(8,2,'enabled'))
    def test_seen_history_includes_generated_token(self):
        q=np.full(16384,-100,np.int32);q[3]=130;q[5]=101
        seen=np.zeros(2048,np.uint8);seen[0]=(1<<3)
        self.assertEqual(sampler_winner(q,seen,[3]),5)
        with self.assertRaisesRegex(ValueError,'history'):sampler_winner(q,seen,[3,5])
        seen[0]|=1<<5;self.assertEqual(sampler_winner(q,seen,[3,5]),3)
if __name__=='__main__':unittest.main()
