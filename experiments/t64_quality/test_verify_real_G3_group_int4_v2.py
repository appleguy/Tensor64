"""Independent readback tests for N64 G3 INT4 FP16 tile packed sources."""
import unittest
import numpy as np
from experiments.t64_quality.export_real_G3_group_int4_v1 import pack_int4_f16_tiles
from experiments.t64_quality.verify_real_G3_group_int4_v2 import (
    SCHEMA,SOURCE_SHA,GROUP_BYTES,HEAD_BYTES,check_int4_f16_segment,
)
class TestPrivateRealG3Readback(unittest.TestCase):
 def test_pack_format_is_not_old_q1(self):
  self.assertIn("FP16tile",SCHEMA)
  self.assertNotIn("b1q14",SCHEMA.lower())
  self.assertEqual(len(SOURCE_SHA),64)
  self.assertEqual(GROUP_BYTES,4227072)
  self.assertEqual(HEAD_BYTES,2113536)
 def test_independent_nibble_and_half_decoder_parity(self):
  rng=np.random.default_rng(33)
  for shape in ((8,64),(32,64),(128,512),(512,512),(512,2304)):
   source=(rng.standard_normal(shape)*.027).astype(np.float32)
   packed=pack_int4_f16_tiles(source)
   count,error=check_int4_f16_segment(memoryview(packed),shape,source,1996)
   self.assertGreaterEqual(count,4)
   self.assertLess(error,1e-3)
 def test_corrupted_nibble_detected(self):
  rng=np.random.default_rng(1996)
  source=(rng.standard_normal((8,64))*.02).astype(np.float32)
  packed=bytearray(pack_int4_f16_tiles(source))
  packed[0]^=0xf
  with self.assertRaisesRegex(RuntimeError,"nibble"):
   check_int4_f16_segment(memoryview(packed),(8,64),source,1996)
 def test_truncated_or_invalid_half_metadata_detected(self):
  src=np.ones((8,64),dtype=np.float32)
  pack=bytearray(pack_int4_f16_tiles(src))
  with self.assertRaisesRegex(RuntimeError,"geometry"):
   check_int4_f16_segment(memoryview(pack[:-1]),(8,64),src,1996)
  pack[-2:]=b"\x7c\x00"
  with self.assertRaisesRegex(RuntimeError,"metadata"):
   check_int4_f16_segment(memoryview(pack),(8,64),src,1996)
if __name__=="__main__":unittest.main()
