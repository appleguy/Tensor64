import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
"""HOST candidate: greedy token is lowest-ID argmax of rounded FP32 logits."""
import ctypes as C
import subprocess
import unittest
import numpy as np
from benchmarks.n64.kernels.abi_v2 import test_head_candidate_v2 as h
from benchmarks.n64.kernels.abi_v2 import test_kernel_repairs_v2 as k

class FloatHead(h.HeadCandidate):
 @classmethod
 def setUpClass(cls):
  super().setUpClass()
  src = k.ROOT / 'benchmarks/n64/kernels'
  lib = build.build_dir() / 'libhead_float_candidate_v2.dylib'
  build.run(['cc', '-std=c11', '-O2', '-shared', '-fPIC', '-ffp-contract=off', '-fno-fast-math', '-I', str(src), str(src/'gemv_i4.c'), str(src/'norm_quant.c'), str(k.HERE/'head_argmax_v2_float_candidate.c'), '-o', str(lib)], check=True)
  cls.lib = C.CDLL(str(lib))
  cls.lib.t64_head_stage_b.argtypes = [C.POINTER(k.Mat), C.POINTER(k.Quant), C.POINTER(C.c_float), C.c_uint, C.POINTER(C.c_uint32)]
  cls.lib.t64_head_stage_b.restype = C.c_int

 def test_rounded_tie_agrees_with_materialized_logits(self):
  w=np.full((8,128),.9999,np.float32)
  w[:,:64]=np.float32(7/32768); w[0,0]=np.float32(6/32768)
  m,c,s=k.matrix(w)
  acts=np.full(128,8191,np.int16); acts[:64]=0; acts[:3]=512
  sums=np.array([1536,8191*64],np.int32)
  q=k.Quant(k.ptr(acts,C.c_int16),k.ptr(sums,C.c_int32),1.0,128)
  logits=np.zeros(8,np.float32); fused=C.c_uint32(); materialized=C.c_uint32()
  self.assertEqual(self.lib.t64_head_stage_b(C.byref(m),C.byref(q),None,8,C.byref(fused)),0)
  self.assertEqual(self.lib.t64_head_stage_b(C.byref(m),C.byref(q),k.ptr(logits,C.c_float),8,C.byref(materialized)),0)
  self.assertTrue(np.all(logits==logits[0]))
  self.assertEqual((fused.value,materialized.value,int(np.argmax(logits))),(0,0,0))

 def test_distinct_float_maximum(self):
  w=np.full((8,64),.05,np.float32); w[3,:]=.1
  m,c,s=k.matrix(w)
  acts=np.full(64,8191,np.int16); sums=np.array([8191*64],np.int32)
  q=k.Quant(k.ptr(acts,C.c_int16),k.ptr(sums,C.c_int32),1.0,64)
  logits=np.zeros(8,np.float32); token=C.c_uint32()
  self.assertEqual(self.lib.t64_head_stage_b(C.byref(m),C.byref(q),k.ptr(logits,C.c_float),8,C.byref(token)),0)
  self.assertEqual((token.value,int(np.argmax(logits))),(3,3))

if __name__=='__main__': unittest.main()
