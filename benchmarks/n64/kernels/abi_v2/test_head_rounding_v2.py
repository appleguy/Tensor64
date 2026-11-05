import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
"""HOST: distinguish integer-score selection from materialized float selection."""
import ctypes as C
import unittest
import numpy as np
from benchmarks.n64.kernels.abi_v2 import test_head_candidate_v2 as h
from benchmarks.n64.kernels.abi_v2 import test_kernel_repairs_v2 as k

class HeadRounding(h.HeadCandidate):
 def test_distinct_integer_scores_round_to_same_float(self):
  w=np.full((8,128),.9999,np.float32)
  w[:,:64]=np.float32(7/32768); w[0,0]=np.float32(6/32768)
  m,c,s=k.matrix(w)
  acts=np.full(128,8191,np.int16); acts[:64]=0; acts[:3]=512
  sums=np.array([1536,8191*64],np.int32)
  q=k.Quant(k.ptr(acts,C.c_int16),k.ptr(sums,C.c_int32),1.0,128)
  scores=np.zeros(8,np.int32); logits=np.zeros(8,np.float32)
  a=C.c_uint32(); b=C.c_uint32()
  self.lib.t64_gemv_i4_q6_checked.argtypes=[C.POINTER(k.Mat),C.POINTER(k.Quant),C.POINTER(C.c_int32)]
  self.assertEqual(self.lib.t64_gemv_i4_q6_checked(C.byref(m),C.byref(q),k.ptr(scores,C.c_int32)),0)
  self.assertEqual(scores.tolist(),[33549332]+[33549333]*7)
  self.assertEqual(self.lib.t64_head_stage_b(C.byref(m),C.byref(q),None,8,C.byref(a)),0)
  self.assertEqual(self.lib.t64_head_stage_b(C.byref(m),C.byref(q),k.ptr(logits,C.c_float),8,C.byref(b)),0)
  self.assertTrue(np.all(logits==logits[0]))
  self.assertEqual((a.value,b.value,int(np.argmax(logits))),(1,1,0))

if __name__=='__main__': unittest.main()
