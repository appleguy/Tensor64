import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
"""HOST candidate: head status and output publication agree in both modes."""
import ctypes as C
import subprocess
import unittest
import numpy as np
from benchmarks.n64.kernels.abi_v2 import test_kernel_repairs_v2 as k

class HeadCandidate(k.Kernels):
 @classmethod
 def setUpClass(cls):
  super().setUpClass()  # builds repository comparison kernels
  src = k.ROOT / 'benchmarks/n64/kernels'
  lib = build.build_dir() / 'libhead_candidate_v2.dylib'
  build.run(['cc', '-std=c11', '-O2', '-shared', '-fPIC', '-ffp-contract=off', '-fno-fast-math', '-I', str(src), str(src/'gemv_i4.c'), str(src/'norm_quant.c'), str(k.HERE/'head_argmax_v2_candidate.c'), '-o', str(lib)], check=True)
  cls.lib = C.CDLL(str(lib))
  cls.lib.t64_head_stage_b.argtypes = [C.POINTER(k.Mat), C.POINTER(k.Quant), C.POINTER(C.c_float), C.c_uint, C.POINTER(C.c_uint32)]
  cls.lib.t64_head_stage_b.restype = C.c_int
 def test_both_modes_reject_nonfinite_logits_without_output(self):
  m, codes, scales = k.matrix(np.full((8,64), .05, np.float32))
  acts = np.full(64,8191,np.int16); sums = np.array([8191*64],np.int32)
  scale = np.float32(np.finfo(np.float32).max / np.float32(8191))
  q = k.Quant(k.ptr(acts,C.c_int16),k.ptr(sums,C.c_int32),float(scale),64)
  logits = np.full(8,-123,np.float32); a=C.c_uint32(); b=C.c_uint32()
  self.assertEqual(self.lib.t64_head_stage_b(C.byref(m),C.byref(q),None,8,C.byref(a)),2)
  self.assertEqual(self.lib.t64_head_stage_b(C.byref(m),C.byref(q),k.ptr(logits,C.c_float),8,C.byref(b)),2)
  self.assertEqual((a.value,b.value),(2**32-1,2**32-1))
  self.assertTrue(np.all(logits == -123))
