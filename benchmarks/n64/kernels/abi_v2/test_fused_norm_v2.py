import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
"""HOST package-local diagnostics for fused normalization; known tail defect."""
import ctypes as C
import unittest
import numpy as np
from benchmarks.n64.kernels.abi_v2.test_kernel_repairs_v2 import Kernels, Quant, ptr

class FusedNorm(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  Kernels.setUpClass()
  cls.lib = Kernels.lib
  cls.lib.t64_norm_quant.argtypes = [C.POINTER(C.c_float), C.POINTER(C.c_float), C.c_uint, C.POINTER(Quant), C.POINTER(C.c_float)]
  cls.lib.t64_norm_quant.restype = C.c_bool
  cls.lib.t64_quantize_act.argtypes = [C.POINTER(C.c_float), C.c_uint, C.POINTER(Quant)]
  cls.lib.t64_quantize_act.restype = C.c_bool

 def test_aligned_fused_matches_separate_quantizer(self):
  rng = np.random.default_rng(340)
  x = rng.normal(size=128).astype(np.float32)
  gamma = rng.uniform(.5, 1.5, 128).astype(np.float32)
  results = []
  for with_output in (False, True):
   codes = np.full(128, -1234, np.int16); sums = np.zeros(2, np.int32)
   y = np.zeros(128, np.float32)
   q = Quant(ptr(codes,C.c_int16),ptr(sums,C.c_int32),0,0)
   self.assertTrue(self.lib.t64_norm_quant(ptr(x,C.c_float),ptr(gamma,C.c_float),128,C.byref(q),ptr(y,C.c_float) if with_output else None))
   results.append((codes.copy(), sums.copy(), q.scale, y))
  np.testing.assert_array_equal(results[0][0], results[1][0])
  np.testing.assert_array_equal(results[0][1], results[1][1])
  self.assertEqual(results[0][2],results[1][2])
  codes = np.zeros(128,np.int16); sums = np.zeros(2,np.int32)
  q = Quant(ptr(codes,C.c_int16),ptr(sums,C.c_int32),0,0)
  self.assertTrue(self.lib.t64_quantize_act(ptr(results[1][3],C.c_float),128,C.byref(q)))
  np.testing.assert_array_equal(codes,results[1][0])
  np.testing.assert_array_equal(sums,results[1][1])
  self.assertEqual(q.scale,results[1][2])

 def test_tail_negative_control_exposes_extra_reads_and_uninitialized_padding(self):
  # Extra allocated elements make the erroneous reads observable without a host buffer overrun.
  x = np.ones(68,np.float32); gamma = np.ones(68,np.float32)
  x[65:] = 2
  codes = np.full(128,-1234,np.int16); sums = np.zeros(2,np.int32)
  q = Quant(ptr(codes,C.c_int16),ptr(sums,C.c_int32),0,0)
  self.assertTrue(self.lib.t64_norm_quant(ptr(x,C.c_float),ptr(gamma,C.c_float),65,C.byref(q),None))
  self.assertTrue(np.all(codes[65:68] == 8191))
  self.assertTrue(np.all(codes[68:] == -1234))
  self.assertEqual(int(sums[1]),int(codes[64:68].astype(np.int32).sum()))
  self.assertNotEqual(int(sums[1]),int(codes[64]))

if __name__ == '__main__': unittest.main()
