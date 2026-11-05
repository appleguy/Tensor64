import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
import unittest
import numpy as np
from benchmarks.n64.kernels.abi_v2 import export_tile_bits_v2 as ex
from benchmarks.n64.kernels.abi_v2.abi_v2 import route_top1, ROUTE_MARGIN_EPSILON

class ABI2(unittest.TestCase):
 def test_direct_and_bridge(self):
  w=np.full((8,64),.7,np.float32)
  direct=ex.pack_tiles(w,scale_format='q15')
  bridge=ex.bridge_fp16_blob_to_q15(ex.pack_tiles(w),8,64)
  self.assertEqual(direct[:-2],bridge[:-2])
  self.assertEqual(int.from_bytes(direct[-2:],'big'),3277)
  self.assertEqual(int.from_bytes(bridge[-2:],'big'),3276)
 def test_model_path_direct(self):
  import torch, types
  w=torch.full((8,64),.7)
  proxy=types.SimpleNamespace(cfg=types.SimpleNamespace(engram_v2=None),named_parameters=lambda:[('q_proj.weight',w)])
  got=ex.dequant_model_weights(proxy,4,scale_format='q15')['q_proj.weight'].numpy()
  expected=ex.unpack_tiles(ex.pack_tiles(w.numpy(),scale_format='q15'),8,64,'q15')
  np.testing.assert_array_equal(got,expected)
 def test_zero_and_range(self):
  self.assertEqual(ex.pack_tiles(np.zeros((8,64),np.float32),scale_format='q15')[-2:],b'\0\0')
  for v in (1e-9, 7.0):
   with self.assertRaises(ValueError):ex.pack_tiles(np.full((8,64),v,np.float32),scale_format='q15')
 def test_ties_and_margin(self):
  self.assertEqual(route_top1([1,1,0]),(0,0.0))
  self.assertEqual(route_top1([0,1,1])[0],1)
  self.assertLess(route_top1([1,1.001])[1], ROUTE_MARGIN_EPSILON)
  with self.assertRaises(ValueError):route_top1([float('nan'),1])
 def test_engram_underflow_and_zero(self):
  self.assertEqual(ex.pack_rows_int4_fp16(np.zeros((1,64),np.float32))[-2:],b'\0\0')
  for v in (1e-8,5e-8):
   with self.assertRaises(ValueError):ex.pack_rows_int4_fp16(np.full((1,64),v,np.float32))
  w=np.full((1,64),.02,np.float32)
  self.assertEqual(ex.unpack_rows_int4_fp16(ex.pack_rows_int4_fp16(w),1).shape,(1,64))
if __name__=='__main__': unittest.main()
