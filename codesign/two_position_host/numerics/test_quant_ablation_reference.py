import unittest
import numpy as np
from quant_ablation_reference import quant_kv,quant_q,factorial

class AblationTest(unittest.TestCase):
    def test_kv_signed_ties_heads_and_zero(self):
        x=np.zeros((2,8,64),np.float32);x[0,0,:7]=[127,.5,1.5,2.5,-.5,-1.5,-2.5]
        c,s,d=quant_kv(x)
        np.testing.assert_array_equal(c[0,0,:7],[127,0,2,2,0,-2,-2]);self.assertEqual(s[0,0],1)
        self.assertEqual(c[1].sum(),0);self.assertGreater(s[1,0],0);self.assertTrue(np.all(d[1]==0))
    def test_query_codes(self):
        x=np.zeros((8,64),np.float32);x[0,:5]=[8191,.5,1.5,-1.5,-8191]
        c,s,_=quant_q(x);np.testing.assert_array_equal(c[0,:5],[8191,0,2,-2,-8191]);self.assertEqual(s[0],1)
    def test_factorial_no_value_change_and_mobius_identity(self):
        rng=np.random.default_rng(55);q=rng.normal(size=(8,64)).astype(np.float32);k=rng.normal(size=(2,8,64)).astype(np.float32);v=np.zeros((2,8,64),np.float32)
        r=factorial(q,k,v)
        for x in r['variants'].values():np.testing.assert_array_equal(x,np.zeros((8,64)))
        for x in r['effects'].values():np.testing.assert_array_equal(x,np.zeros((8,64)))
        v=rng.normal(size=(2,8,64)).astype(np.float32);r=factorial(q,k,v)
        np.testing.assert_allclose(sum(r['effects'].values()),r['variants'][7]-r['variants'][0],atol=2e-15,rtol=0)
        for p in r['probs'].values():np.testing.assert_allclose(p.sum(1),1,atol=3e-16,rtol=0)
    def test_invalid(self):
        with self.assertRaises(ValueError):quant_kv(np.zeros((2,7,64)))
        with self.assertRaises(ValueError):quant_q(np.full((8,64),np.nan))
if __name__=='__main__':unittest.main()
