import unittest
import numpy as np
from later_reference import reconstruct,expf

class LaterReferenceTest(unittest.TestCase):
    def test_singleton_and_grouped_values(self):
        q=np.zeros((8,64),np.float32); k=np.zeros((2,1,64),np.int8); s=np.array([[0.25],[0.5]],np.float32)
        v=np.zeros((2,1,64),np.int8);v[0,0,0]=4;v[1,0,0]=-2
        r=reconstruct(q,k,s,v,s)
        np.testing.assert_array_equal(r['prob'],np.ones((8,1),np.float32))
        np.testing.assert_array_equal(r['a'][:,0],np.array([1]*4+[-1]*4,np.float32))
        np.testing.assert_array_equal(r['kdots'],np.zeros((8,1),np.int32))
    def test_two_tokens_weighting_and_integer_dots(self):
        q=np.ones((8,64),np.float32);k=np.zeros((2,2,64),np.int8);k[:,1,:]=1
        v=np.zeros_like(k);v[:,0,:]=10;v[:,1,:]=-5
        s=np.ones((2,2),np.float32)*np.float32(.01)
        r=reconstruct(q,k,s,v,s)
        self.assertTrue(np.all(r['prob'][:,1]>r['prob'][:,0]))
        self.assertTrue(np.all(r['kdots'][:,0]==0));self.assertTrue(np.all(r['kdots'][:,1]==64*8191))
        expected=r['wcodes'][:,0].astype(np.int32)*10-r['wcodes'][:,1].astype(np.int32)*5
        np.testing.assert_array_equal(r['vdots'][:,0],expected)
    def test_exp_and_rejection(self):
        self.assertEqual(expf(0),np.float32(1));self.assertEqual(expf(-90),np.float32(0))
        with self.assertRaises(ValueError): reconstruct(np.zeros((8,64)),np.zeros((2,0,64)),np.zeros((2,0)),np.zeros((2,0,64)),np.zeros((2,0)))
if __name__=='__main__':unittest.main()
