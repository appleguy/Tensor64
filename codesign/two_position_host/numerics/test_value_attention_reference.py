import unittest
import numpy as np
from value_attention_reference import singleton

class SingletonTests(unittest.TestCase):
    def test_zero_and_scale_floor(self):
        vc,vs,wc,ws,dots,a=singleton(np.zeros(128,np.float32))
        self.assertTrue(np.all(vc==0) and np.all(dots==0) and np.all(a==0))
        np.testing.assert_array_equal(ws,np.full(8,np.float32(1e-12)))
        self.assertTrue(np.all(wc>0))
    def test_heads_and_extrema(self):
        x=np.zeros((2,64),np.float32); x[0,:2]=[127,-127]; x[1,:2]=[63.5,-63.5]
        vc,vs,wc,ws,dots,a=singleton(x.ravel())
        np.testing.assert_array_equal(vc.reshape(2,64)[:,:2],[[127,-127],[127,-127]])
        np.testing.assert_array_equal(vs,[1,0.5])
        np.testing.assert_array_equal(wc,np.full(8,32767))
        np.testing.assert_array_equal(a.reshape(8,64)[0],a.reshape(8,64)[3])
        np.testing.assert_array_equal(a.reshape(8,64)[4],a.reshape(8,64)[7])
        np.testing.assert_allclose(a.reshape(8,64)[4],a.reshape(8,64)[0]*0.5,rtol=0,atol=0)
    def test_nearest_even_signed_ties(self):
        x=np.zeros(128,np.float32); x[:7]=[127,0.5,1.5,2.5,-0.5,-1.5,-2.5]
        vc,*_=singleton(x)
        np.testing.assert_array_equal(vc[:7],[127,0,2,2,0,-2,-2])
    def test_invalid(self):
        for x in (np.zeros(127), np.full(128,np.nan)):
            with self.assertRaises(ValueError): singleton(x)

if __name__=='__main__': unittest.main()
