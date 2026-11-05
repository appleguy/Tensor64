import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
"""Synthetic negative control for materialized versus fused head status."""
import ctypes as C
import unittest
import numpy as np
from benchmarks.n64.kernels.abi_v2.test_kernel_repairs_v2 import Kernels, Quant, matrix, ptr

class HeadNonfinite(Kernels):
 def test_materialization_changes_status_for_valid_finite_scale(self):
  m, codes, scales = matrix(np.full((8, 64), .05, np.float32))
  acts = np.full(64, 8191, np.int16)
  sums = np.array([8191 * 64], np.int32)
  scale = np.float32(np.finfo(np.float32).max / np.float32(8191))
  q = Quant(ptr(acts, C.c_int16), ptr(sums, C.c_int32), float(scale), 64)
  logits = np.full(8, -123, np.float32)
  fused, materialized = C.c_uint32(), C.c_uint32()
  a = self.lib.t64_head_stage_b(C.byref(m), C.byref(q), None, 8, C.byref(fused))
  b = self.lib.t64_head_stage_b(C.byref(m), C.byref(q), ptr(logits, C.c_float), 8, C.byref(materialized))
  self.assertEqual((a, fused.value), (0, 0))
  self.assertEqual((b, materialized.value), (2, 2**32 - 1))
  self.assertTrue(np.all(logits == -123))

if __name__ == '__main__': unittest.main()
