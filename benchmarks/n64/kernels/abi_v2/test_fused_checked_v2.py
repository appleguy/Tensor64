import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
"""HOST isolated candidate: fused tails vs separate quantization."""
import ctypes as C
import pathlib
import subprocess
import unittest
import numpy as np
from benchmarks.n64.kernels.abi_v2.test_kernel_repairs_v2 import Kernels, Quant, ptr, ROOT, HERE

class Candidate(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  Kernels.setUpClass()  # builds repository comparison kernels
  target = build.build_dir() / 'libnorm_checked_v2.dylib'
  build.run(['cc','-std=c11','-O2','-shared','-fPIC','-frounding-math','-ffp-contract=off','-fno-fast-math','-I',str(ROOT/'benchmarks/n64/kernels'),str(HERE/'norm_quant_v2_checked.c'),'-o',str(target)],check=True)
  cls.lib = C.CDLL(str(target))
  cls.lib.t64_norm_quant.argtypes = [C.POINTER(C.c_float),C.POINTER(C.c_float),C.c_uint,C.POINTER(Quant),C.POINTER(C.c_float)]
  cls.lib.t64_norm_quant.restype = C.c_bool
  cls.lib.t64_quantize_act.argtypes = [C.POINTER(C.c_float),C.c_uint,C.POINTER(Quant)]
  cls.lib.t64_quantize_act.restype = C.c_bool

 def test_tails_and_aligned_with_and_without_y(self):
  rng = np.random.default_rng(340)
  for n in (1,2,3,4,63,64,65,66,67,68,127,128,129):
   x = rng.normal(size=n).astype(np.float32); gamma = rng.uniform(.5,1.5,n).astype(np.float32)
   padded = ((n+63)//64)*64
   results=[]
   for output in (False,True):
    codes=np.full(padded,-1234,np.int16); sums=np.zeros(padded//64,np.int32); y=np.empty(n,np.float32)
    q=Quant(ptr(codes,C.c_int16),ptr(sums,C.c_int32),0,0)
    self.assertTrue(self.lib.t64_norm_quant(ptr(x,C.c_float),ptr(gamma,C.c_float),n,C.byref(q),ptr(y,C.c_float) if output else None))
    self.assertTrue(np.all(codes[n:]==0),n)
    np.testing.assert_array_equal(sums,codes.reshape(-1,64).astype(np.int32).sum(axis=1))
    results.append((codes,sums,q.scale,y))
   np.testing.assert_array_equal(results[0][0],results[1][0]); np.testing.assert_array_equal(results[0][1],results[1][1])
   codes=np.empty(padded,np.int16); sums=np.empty(padded//64,np.int32); q=Quant(ptr(codes,C.c_int16),ptr(sums,C.c_int32),0,0)
   self.assertTrue(self.lib.t64_quantize_act(ptr(results[1][3],C.c_float),n,C.byref(q)))
   np.testing.assert_array_equal(codes,results[1][0]); np.testing.assert_array_equal(sums,results[1][1]); self.assertEqual(q.scale,results[1][2])

 def test_rejects_empty_and_null(self):
  self.assertFalse(self.lib.t64_norm_quant(None,None,0,None,None))

if __name__ == '__main__': unittest.main()
