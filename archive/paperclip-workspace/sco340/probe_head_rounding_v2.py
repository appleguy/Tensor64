import ctypes as C
import numpy as np
import test_head_candidate_v2 as h
import test_kernel_repairs_v2 as k
h.HeadCandidate.setUpClass()
w=np.full((8,128),.9999,np.float32)
w[:,:64]=np.float32(7/32768)
w[0,0]=np.float32(6/32768)
m,c,s=k.matrix(w)
a=np.full(128,8191,np.int16);a[:64]=0;a[0]=512;a[1]=512;a[2]=512
sums=np.array([1536,8191*64],np.int32)
q=k.Quant(k.ptr(a,C.c_int16),k.ptr(sums,C.c_int32),1.0,128)
scores=np.zeros(8,np.int32);logits=np.zeros(8,np.float32); token=C.c_uint32()
lib=h.HeadCandidate.lib
lib.t64_gemv_i4_q6_checked.argtypes=[C.POINTER(k.Mat),C.POINTER(k.Quant),C.POINTER(C.c_int32)]
print('gemv',lib.t64_gemv_i4_q6_checked(C.byref(m),C.byref(q),k.ptr(scores,C.c_int32)))
print('head',lib.t64_head_stage_b(C.byref(m),C.byref(q),k.ptr(logits,C.c_float),8,C.byref(token)))
print('scores',scores.tolist(),'logits',logits.tolist(),'token',token.value,'float_argmax',int(np.argmax(logits)))
