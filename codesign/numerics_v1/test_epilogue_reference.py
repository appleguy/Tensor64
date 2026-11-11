import ctypes
from fractions import Fraction
from pathlib import Path
import random
import subprocess
import tempfile
import unittest
import torch
from codesign.numerics_v1.epilogue_reference import epilogue_q16, fake_quant

HERE=Path(__file__).resolve().parent

class EpilogueTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory(dir='/Volumes/NVM/AI_Agent_Runtime/tmp')
        root=Path(cls.tmp.name); c=root/'test.c'; so=root/'test.dylib'
        c.write_text('#include "epilogue_candidate.h"\nint f(int32_t x,uint32_t s,int32_t *o){return t64_epilogue_q16(x,s,o);}\n')
        subprocess.run(['cc','-O2','-dynamiclib','-I',str(HERE),str(c),'-o',str(so)],check=True)
        cls.fn=ctypes.CDLL(str(so)).f
        cls.fn.argtypes=[ctypes.c_int32,ctypes.c_uint32,ctypes.POINTER(ctypes.c_int32)]; cls.fn.restype=ctypes.c_int
    @classmethod
    def tearDownClass(cls): cls.tmp.cleanup()

    def test_random_extremes_and_exact_rounding(self):
        rng=random.Random(1996)
        cases=[(-2147483648,0x7fffffff),(2147483647,0x7fffffff),(-1,1<<20),(1,1<<20),(0,0),(-2147483648,1)]
        cases.extend((rng.randint(-2147483648,2147483647),rng.randint(0,0x7fffffff)) for _ in range(1200))
        for dot,scale in cases:
            output=ctypes.c_int32(123)
            ok=self.fn(dot,scale,ctypes.byref(output))
            numerator=dot*scale
            expected=(1 if numerator>=0 else -1)*((abs(numerator)+(1<<20))>>21)
            fits=-2147483648 <= expected <= 2147483647
            self.assertEqual(bool(ok),fits)
            if fits:
                self.assertEqual(output.value,expected)
                self.assertEqual(epilogue_q16(torch.tensor([dot],dtype=torch.int64),scale).item(),expected)
            else:
                self.assertEqual(output.value,123)
                with self.assertRaises(ValueError): epilogue_q16(torch.tensor([dot],dtype=torch.int64),scale)

    def test_real_scale_error_bound(self):
        rng=random.Random(42)
        for _ in range(500):
            dot=rng.randint(-1000000,1000000); scale=Fraction(rng.randrange(2**31),2**31)+Fraction(1,2**34)
            code=round(scale*2**31)
            got=Fraction(epilogue_q16(torch.tensor([dot],dtype=torch.int64),code).item(),65536)
            exact=Fraction(dot,64)*scale
            self.assertLessEqual(abs(got-exact), Fraction(abs(dot),2**38)+Fraction(1,2**17))

    def test_fake_quant_forward_gradient_and_failure(self):
        dots=torch.tensor([-100000,0,123456],dtype=torch.int32)
        scale=torch.tensor(0.125,requires_grad=True)
        y=fake_quant(dots,scale)
        self.assertTrue(torch.equal(y,epilogue_q16(dots,1<<28).float()/65536))
        y.sum().backward(); self.assertEqual(scale.grad.item(),dots.float().sum().item()/64)
        with self.assertRaises(ValueError): fake_quant(dots,torch.tensor(1.0))
        with self.assertRaises(ValueError): epilogue_q16(torch.tensor([2**31],dtype=torch.int64),1)
        out=ctypes.c_int32(42); self.assertEqual(self.fn(1,0x80000000,ctypes.byref(out)),0); self.assertEqual(out.value,42)

if __name__=='__main__': unittest.main()
