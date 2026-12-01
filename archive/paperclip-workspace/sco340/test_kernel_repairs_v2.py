"""HOST checked C-kernel repair cases, source-bound by input_binding_v1.json."""
import ctypes as C, hashlib, json, pathlib, subprocess, unittest
import numpy as np
import export_tile_bits_v2 as ex
HERE=pathlib.Path(__file__).resolve().parent
ROOT=pathlib.Path('/Volumes/NVM/AI_Coding_Projects/Tensor64')
class Mat(C.Structure):
 _fields_=[('rows',C.c_uint),('cols',C.c_uint),('codes',C.POINTER(C.c_uint8)),('scales',C.POINTER(C.c_uint8))]
class Quant(C.Structure):
 _fields_=[('act',C.POINTER(C.c_int16)),('sums',C.POINTER(C.c_int32)),('scale',C.c_float),('cols',C.c_uint)]
def ptr(a,t):return a.ctypes.data_as(C.POINTER(t))
def matrix(w):
 rows,cols=w.shape; blob=ex.pack_tiles(w,scale_format='q15'); n=rows*cols//2
 c=np.frombuffer(blob[:n],np.uint8).copy();s=np.frombuffer(blob[n:],np.uint8).copy()
 return Mat(rows,cols,ptr(c,C.c_uint8),ptr(s,C.c_uint8)),c,s
class Kernels(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  binding=json.loads((HERE/'input_binding_v1.json').read_text())
  for x in binding['inputs']:
   p=pathlib.Path(x['path'])
   if hashlib.sha256(p.read_bytes()).hexdigest()!=x['sha256']:raise RuntimeError('changed input: '+str(p))
  src=ROOT/'benchmarks/n64/kernels'; lib=HERE/'libkernel_repair_v2.dylib'
  subprocess.run(['cc','-std=c11','-O2','-shared','-fPIC','-ffp-contract=off','-fno-fast-math',str(src/'gemv_i4.c'),str(src/'norm_quant.c'),str(src/'head_argmax.c'),'-o',str(lib)],check=True)
  cls.lib=C.CDLL(str(lib))
  cls.lib.t64_mat_get_code.argtypes=[C.POINTER(Mat),C.c_uint,C.c_uint];cls.lib.t64_mat_get_code.restype=C.c_int
  cls.lib.t64_gemv_i4_q6_checked.argtypes=[C.POINTER(Mat),C.POINTER(Quant),C.POINTER(C.c_int32)];cls.lib.t64_gemv_i4_q6_checked.restype=C.c_int
  cls.lib.t64_head_stage_b.argtypes=[C.POINTER(Mat),C.POINTER(Quant),C.POINTER(C.c_float),C.c_uint,C.POINTER(C.c_uint32)];cls.lib.t64_head_stage_b.restype=C.c_int
 def test_head_overflow_checked_in_both_paths(self):
  rows,cols=8,704;m,c,s=matrix(np.full((rows,cols),-6.99,np.float32))
  a=np.full(cols,8191,np.int16);sums=np.full(cols//64,8191*64,np.int32);q=Quant(ptr(a,C.c_int16),ptr(sums,C.c_int32),1,cols)
  scores=np.zeros(rows,np.int32);token=C.c_uint32(0)
  self.assertEqual(self.lib.t64_gemv_i4_q6_checked(C.byref(m),C.byref(q),ptr(scores,C.c_int32)),4)
  self.assertEqual(self.lib.t64_head_stage_b(C.byref(m),C.byref(q),None,rows,C.byref(token)),4)
  self.assertEqual(token.value,2**32-1)
 def test_head_tie_fused_and_materialized(self):
  m,c,s=matrix(np.full((8,128),.05,np.float32));a=np.ones(128,np.int16);sums=np.full(2,64,np.int32);q=Quant(ptr(a,C.c_int16),ptr(sums,C.c_int32),1,128)
  logits=np.zeros(8,np.float32);t1=C.c_uint32();t2=C.c_uint32()
  self.assertEqual(self.lib.t64_head_stage_b(C.byref(m),C.byref(q),None,8,C.byref(t1)),0)
  self.assertEqual(self.lib.t64_head_stage_b(C.byref(m),C.byref(q),ptr(logits,C.c_float),8,C.byref(t2)),0)
  self.assertTrue(np.all(logits==logits[0]));self.assertEqual((t1.value,t2.value),(0,0))
 def test_short_group_explicit_storage_dimensions(self):
  w=np.zeros((16,128),np.float32);w[8:,64:80]=.07;m,c,s=matrix(w)
  expected=ex._decode_code_matrix(bytes(c),16,128)
  for row in range(16):
   for col in range(128):self.assertEqual(self.lib.t64_mat_get_code(C.byref(m),row,col),int(expected[row,col]))
if __name__=='__main__':unittest.main()
