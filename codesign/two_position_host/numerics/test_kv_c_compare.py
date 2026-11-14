"""Tests for stopping at the earliest invalid route or token history."""
import unittest
import numpy as np
from kv_c_compare import first_mismatch, instrument

class AlignmentTest(unittest.TestCase):
    def routes(self):
        base=np.arange(30).reshape(3,10)%10
        return {n:base.copy() for n in ('c','ordinary','identity','enabled')}
    def test_aligned(self):self.assertIsNone(first_mismatch([1,2,3],[1,2,3],self.routes()))
    def test_route_stops_before_later_token(self):
        r=self.routes();r['enabled'][1,4]=9
        self.assertEqual(first_mismatch([1,2,3],[1,2,4],r),{'position':1,'kind':'route','path':'enabled','layer':4,'c':4,'qat':9})
    def test_token_mismatch_before_route(self):
        r=self.routes();r['ordinary'][2,3]=9
        self.assertEqual(first_mismatch([1,2,3],[1,4,3],r),{'position':1,'kind':'token_history','c':4,'qat':2})
    def test_missing_or_bad_shape_rejected(self):
        r=self.routes();r['ordinary']=r['ordinary'][:2]
        with self.assertRaisesRegex(ValueError,'geometry'):first_mismatch([1,2,3],[1,2,3],r)
        with self.assertRaisesRegex(ValueError,'geometry'):first_mismatch([1,2,3],[1,2],self.routes())
    def test_source_drift_rejected(self):
        with self.assertRaisesRegex(ValueError,'source drift'):instrument('int e_step(void) { return 0; }')

if __name__=='__main__':unittest.main()
