import math
import random
import unittest
import torch
from codesign.numerics_v1.qat_reference import rms512
from codesign.numerics_v1.rms_bounds import rms512_bound,INTEGER_ROUNDING_BOUND

class RMSBoundTest(unittest.TestCase):
    def test_randomized_certificate(self):
        rng=random.Random(1996)
        for k in range(200):
            q=[rng.randint(-2047,2047) for _ in range(512)]
            if k==0: q=[0]*512
            e=rng.randrange(10000) if k else 0
            u=[v+rng.uniform(-.499999,.499999) for v in q]
            delta=max(0,e+rng.uniform(-.499999,.499999))
            norm=math.sqrt(sum(v*v for v in u)+delta)
            truth=[v*math.sqrt(512)/norm if norm else 0 for v in u]
            fixed=rms512(torch.tensor(q,dtype=torch.int16),e).double().tolist()
            error=max(abs(a-b/65536) for a,b in zip(truth,fixed))
            self.assertLessEqual(error,rms512_bound(q,e)+1e-12)

    def test_rounding_bound_and_zero_total(self):
        for q,e in [([0]*512,0),([1]+[0]*511,0),([2047]*512,2**31-1),([-2047]*512,0)]:
            out=rms512(torch.tensor(q,dtype=torch.int16),e).tolist()
            total=sum(v*v for v in q)+e
            if total:
                error=max(abs(v/65536-c*math.sqrt(512/total)) for c,v in zip(q,out))
                self.assertLessEqual(error,INTEGER_ROUNDING_BOUND)
            else:
                self.assertEqual(max(out),0)
                self.assertEqual(rms512_bound(q,e),math.sqrt(512))
        with self.assertRaises(ValueError): rms512_bound([0]*511,0)
        with self.assertRaises(ValueError): rms512_bound([0]*512,-1)

if __name__=='__main__': unittest.main()
