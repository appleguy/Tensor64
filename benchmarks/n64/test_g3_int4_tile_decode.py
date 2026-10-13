"""Cross-language N64 G3 FP16 tile-scale parity with CPU host compiler."""
from __future__ import annotations
import ctypes
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
import numpy as np
from experiments.t64_quality.export_real_G3_group_int4_v1 import (
    GROUP_BYTES,LAYER_BYTES,MATRIX_NAMES,dims,expected_b1_bytes,
    pack_int4_f16_tiles,decode_cell
)

SRC=Path(__file__).with_name("g3_int4_tile_decode.c")
class TestG3PackNativeCReadback(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  compiler=shutil.which("clang") or shutil.which("cc")
  if not compiler:raise unittest.SkipTest("no host C compiler")
  cls.temp=tempfile.TemporaryDirectory()
  suffix=".dylib" if sys.platform=="darwin" else ".so"
  library=Path(cls.temp.name)/("g3_scale"+suffix)
  cmd=[compiler,"-std=c11","-O2","-Wall","-Wextra","-Werror","-fPIC",
       "-shared",str(SRC),"-o",str(library)]
  if sys.platform!="darwin":cmd.append("-lm")
  subprocess.run(cmd,check=True,capture_output=True,text=True)
  cls.lib=ctypes.CDLL(str(library))
  cls.lib.t64_g3_int4_matrix_packed_bytes.restype=ctypes.c_size_t
  cls.lib.t64_g3_int4_matrix_packed_bytes.argtypes=[ctypes.c_uint32,ctypes.c_uint32]
  cls.lib.t64_g3_decode_cell.restype=ctypes.c_bool
  cls.lib.t64_g3_decode_cell.argtypes=[ctypes.POINTER(ctypes.c_uint8),ctypes.c_size_t,
       ctypes.c_uint32,ctypes.c_uint32,ctypes.c_uint32,ctypes.c_uint32,ctypes.POINTER(ctypes.c_float)]
  cls.lib.t64_g3_validate_group.restype=ctypes.c_bool
  cls.lib.t64_g3_validate_group.argtypes=[
    ctypes.POINTER(ctypes.c_uint8),ctypes.c_size_t,ctypes.POINTER(ctypes.c_float)]
 @classmethod
 def tearDownClass(cls):
  if hasattr(cls,"temp"):cls.temp.cleanup()
 def test_exact_physical_g3_group_geometry(self):
  self.assertEqual(self.lib.t64_g3_int4_matrix_packed_bytes(8192,512),2113536)
  self.assertEqual(sum(self.lib.t64_g3_int4_matrix_packed_bytes(*dims(k)) for k in MATRIX_NAMES),LAYER_BYTES)
  self.assertEqual(2*LAYER_BYTES,GROUP_BYTES)
  self.assertEqual(self.lib.t64_g3_int4_matrix_packed_bytes(7,64),0)
 def test_quantized_F16_scale_C_readback_equals_independent_python(self):
  rng=np.random.default_rng(1776)
  for shape in ((8,64),(32,64),(128,512),(512,512),(2304,512),(512,2304)):
   weights=rng.standard_normal(shape).astype(np.float32)*.016
   packed=pack_int4_f16_tiles(weights)
   self.assertEqual(len(packed),expected_b1_bytes(*shape))
   cbuf=(ctypes.c_uint8*len(packed)).from_buffer_copy(packed)
   for row,col in ((0,0),(0,63),(7,31),(shape[0]//2,shape[1]//2),(shape[0]-1,shape[1]-1)):
    output=ctypes.c_float()
    ok=self.lib.t64_g3_decode_cell(cbuf,len(packed),*shape,row,col,ctypes.byref(output))
    self.assertTrue(ok)
    self.assertAlmostEqual(output.value,decode_cell(packed,*shape,row,col),places=6)
   malformed=ctypes.c_float()
   self.assertFalse(self.lib.t64_g3_decode_cell(cbuf,len(packed)-1,*shape,0,0,ctypes.byref(malformed)))
   self.assertFalse(self.lib.t64_g3_decode_cell(cbuf,len(packed),*shape,*shape,ctypes.byref(malformed)))
 def test_trained_group_full_2layer_record_validation(self):
  # This fixture is synthetic only. Actual 80k trained weights are validated
  # independently on WRX80; the host C validator must agree on byte layout.
  from experiments.t64_quality.export_real_G3_group_int4_v1 import MATRIX_NAMES,dims
  rng=np.random.default_rng(2026)
  matrices=[]
  for layer in range(2):
   for name in MATRIX_NAMES:
    a=(rng.standard_normal(dims(name))*.02).astype(np.float32)
    matrices.append(pack_int4_f16_tiles(a))
  joined=bytearray().join(matrices)
  self.assertEqual(len(joined),GROUP_BYTES)
  mem=(ctypes.c_uint8*len(joined)).from_buffer_copy(joined)
  val=ctypes.c_float()
  self.assertTrue(self.lib.t64_g3_validate_group(mem,len(joined),ctypes.byref(val)))
  self.assertGreater(val.value,0.)
  self.assertFalse(self.lib.t64_g3_validate_group(mem,len(joined)-2,ctypes.byref(val)))
  # First matrix scale begins after its 512x512 INT4 code plane.
  corrupt=bytearray(joined);corrupt[512*512//2:512*512//2+2]=b"\x7c\x00"
  bad=(ctypes.c_uint8*len(corrupt)).from_buffer_copy(corrupt)
  self.assertFalse(self.lib.t64_g3_validate_group(bad,len(corrupt),ctypes.byref(val)))
 def test_invalid_half_scale_rejected_not_trusted(self):
  src=np.ones((8,64),dtype=np.float32)
  packed=bytearray(pack_int4_f16_tiles(src))
  packed[-2:]=b"\x7c\x00"
  ptr=(ctypes.c_uint8*len(packed)).from_buffer_copy(packed)
  out=ctypes.c_float()
  self.assertFalse(self.lib.t64_g3_decode_cell(ptr,len(packed),8,64,0,0,ctypes.byref(out)))
if __name__=="__main__":unittest.main()
