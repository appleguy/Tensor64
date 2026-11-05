import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
"""HOST regression: rounded reciprocal activation path, not full-model parity."""
import ctypes as C
import unittest
import numpy as np
from benchmarks.n64.kernels.abi_v2.test_kernel_repairs_v2 import Kernels, Quant, ptr

class Activation(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  Kernels.setUpClass()
  cls.lib = Kernels.lib
  cls.lib.t64_quantize_act.argtypes = [C.POINTER(C.c_float), C.c_uint, C.POINTER(Quant)]
  cls.lib.t64_quantize_act.restype = C.c_bool

 def run_quant(self, x):
  x = np.ascontiguousarray(x, dtype=np.float32)
  n = ((len(x) + 63) // 64) * 64
  codes = np.full(n, -1234, dtype=np.int16)
  sums = np.full(n // 64, -1234, dtype=np.int32)
  q = Quant(ptr(codes, C.c_int16), ptr(sums, C.c_int32), 0, 0)
  ok = self.lib.t64_quantize_act(ptr(x, C.c_float), len(x), C.byref(q))
  return ok, q, codes, sums

 def test_reciprocal_discriminator_and_padding(self):
  rng = np.random.default_rng(173)
  found = None
  for _ in range(200):
   x = rng.uniform(-10, 10, 704).astype(np.float32)
   scale = np.float32(np.max(np.abs(x)) / np.float32(8191))
   inverse = np.float32(np.float32(1) / scale)
   mul = np.rint(x * inverse)
   div = np.rint(x / scale)
   if np.any(mul != div):
    found = (x, scale, mul, div)
    break
  self.assertIsNotNone(found, 'synthetic negative control did not discriminate')
  x, scale, mul, div = found
  ok, q, codes, sums = self.run_quant(x)
  self.assertTrue(ok)
  np.testing.assert_array_equal(codes, np.clip(mul, -8191, 8191).astype(np.int16))
  self.assertFalse(np.array_equal(codes, div.astype(np.int16)))
  self.assertEqual(np.float32(q.scale).tobytes(), scale.tobytes())
  np.testing.assert_array_equal(sums, codes.reshape(-1, 64).astype(np.int32).sum(axis=1))
  ok, q, codes, sums = self.run_quant(x[:80])
  self.assertTrue(ok)
  self.assertTrue(np.all(codes[80:] == 0))
  self.assertEqual(int(sums[1]), int(codes[64:80].astype(np.int32).sum()))

 def test_ties_zero_and_nonfinite(self):
  x = np.array([8191, .5, 1.5, 2.5, -.5, -1.5, -2.5, -0.0], np.float32)
  ok, q, codes, sums = self.run_quant(x)
  self.assertTrue(ok)
  np.testing.assert_array_equal(codes[:8], [8191, 0, 2, 2, 0, -2, -2, 0])
  self.assertTrue(np.all(codes[8:] == 0))
  for bad in (np.nan, np.inf, -np.inf):
   x = np.array([0, bad], np.float32)
   self.assertFalse(self.run_quant(x)[0])

if __name__ == '__main__': unittest.main()
