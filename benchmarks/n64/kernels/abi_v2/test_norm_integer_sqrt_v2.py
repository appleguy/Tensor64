import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
"""HOST candidate comparison; this does not establish target arithmetic."""
import ctypes as C
import pathlib
import subprocess
import tempfile
import unittest
import numpy as np
from benchmarks.n64.kernels.abi_v2.test_kernel_repairs_v2 import Quant, ptr, ROOT, HERE

class IntegerSqrtNorm(unittest.TestCase):
 def test_against_host_sqrt_candidate(self):
  with build.TemporaryDirectory() as directory:
   libs=[]
   for name, sources in [('host',['norm_quant_v2_checked.c']),('integer',['norm_quant_integer_sqrt_v2.c','sqrt_f32_v2.c'])]:
    target=pathlib.Path(directory)/(name+'.dylib')
    build.run(['cc','-std=c11','-O2','-shared','-fPIC','-frounding-math','-ffp-contract=off','-fno-fast-math','-I',str(ROOT/'benchmarks/n64/kernels'),*[str(HERE/s) for s in sources],'-o',str(target)],check=True)
    lib=C.CDLL(str(target)); lib.t64_norm_quant.argtypes=[C.POINTER(C.c_float),C.POINTER(C.c_float),C.c_uint,C.POINTER(Quant),C.POINTER(C.c_float)]; lib.t64_norm_quant.restype=C.c_bool; libs.append(lib)
   rng=np.random.default_rng(34004)
   for n in (1,3,63,64,65,127,128,129,704):
    for case in range(20):
     x=(rng.normal(size=n)*10**rng.uniform(-4,4)).astype(np.float32); gamma=rng.uniform(-2,2,n).astype(np.float32)
     results=[]
     for lib in libs:
      codes=np.full(((n+63)//64)*64,-1234,np.int16); sums=np.full(len(codes)//64,-1234,np.int32); y=np.full(n,-1234,np.float32); q=Quant(ptr(codes,C.c_int16),ptr(sums,C.c_int32),0,0)
      self.assertTrue(lib.t64_norm_quant(ptr(x,C.c_float),ptr(gamma,C.c_float),n,C.byref(q),ptr(y,C.c_float)))
      results.append((codes,sums,np.float32(q.scale).view(np.uint32),y.view(np.uint32),q.cols))
     for a,b in zip(*results): np.testing.assert_array_equal(a,b)
   for lib in libs:
    x=np.array([1,np.inf],np.float32); gamma=np.ones(2,np.float32); codes=np.full(64,1234,np.int16); sums=np.array([1234],np.int32); y=np.full(2,1234,np.float32); q=Quant(ptr(codes,C.c_int16),ptr(sums,C.c_int32),2.0,77)
    self.assertFalse(lib.t64_norm_quant(ptr(x,C.c_float),ptr(gamma,C.c_float),2,C.byref(q),ptr(y,C.c_float)))
    self.assertTrue(np.all(codes==1234)); self.assertEqual(sums[0],1234); self.assertTrue(np.all(y==1234)); self.assertEqual((q.scale,q.cols),(2.0,77))
if __name__=='__main__': unittest.main()
