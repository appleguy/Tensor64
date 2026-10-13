"""Offline b1q14 ROM-layout byte-exact tests; no GPU, SC64, model export."""
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from experiments.t64_quality.export_real_G3_group_int4_v1 import (
    GROUP_BYTES,LAYER_BYTES,HEAD_BYTES,MATRIX_NAMES,
    check_checkpoint,decode_cell,dims,expected_b1_bytes,
    export,sha,validate_quant_tile,pack_int4_f16_tiles,
)

class TrainedG3INT4PrivatePack(unittest.TestCase):
 def test_geometry_matches_raw_n64_physical_stream_group(self):
  self.assertEqual(sum(expected_b1_bytes(*dims(k)) for k in MATRIX_NAMES),LAYER_BYTES)
  self.assertEqual(GROUP_BYTES,2*LAYER_BYTES)
  self.assertEqual(HEAD_BYTES,expected_b1_bytes(8192,512))
  self.assertEqual(GROUP_BYTES,4227072)
 def test_independent_signed_packed_decode_matches_tile_codes(self):
  rng=np.random.default_rng(1996)
  for shape in ((8,64),(32,64),(128,512),(512,512),(512,2304)):
   w=(rng.standard_normal(shape)*0.017).astype(np.float32)
   packed=pack_int4_f16_tiles(w)
   self.assertEqual(len(packed),expected_b1_bytes(*shape))
   res=validate_quant_tile(packed,w,matrix_key="fixture")
   self.assertEqual(res["sample_count"],5)
   self.assertLess(res["max_abs_decoding_minus_FP_fake_quant"],1e-4)
   for row,col in ((0,0),(shape[0]-1,shape[1]-1)):
    cell=decode_cell(packed,*shape,row,col)
    self.assertTrue(np.isfinite(cell))
 def test_first_block_word_is_genuine_rsp_laned_big_endian(self):
  w=np.zeros((8,64),dtype=np.float32)
  w[0,:4]=[-7,-3,2,7]
  w[7,:4]=[-5,-2,4,6]
  blob=pack_int4_f16_tiles(w)
  first=struct.unpack_from(">H",blob,0)[0]
  last=struct.unpack_from(">H",blob,14)[0]
  self.assertEqual(first &15,1)
  self.assertEqual((first>>12)&15,15)
  self.assertEqual(last &15,3)
  self.assertEqual((last>>12)&15,14)
 def test_created_private_root_must_be_absent_even_if_source_missing(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d)
   with self.assertRaises(RuntimeError):
    export(root/"missing.pt",root/"missing_receipt.json",root/"asset")
   self.assertFalse((root/"asset").exists())
   (root/"asset").mkdir()
   with self.assertRaises(RuntimeError):
    export(root/"missing.pt",root/"missing_receipt.json",root/"asset")
 def test_export_rejects_mismatched_legacy_receipt(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);source=root/"ck.pt";source.write_bytes(b"not G3")
   receipt=root/"receipt.json";receipt.write_text(json.dumps({"state":"COMPLETE"}))
   with self.assertRaisesRegex(RuntimeError,"checkpoint SHA"):
    export(source,receipt,root/"out")
   self.assertFalse((root/"out").exists())
if __name__=="__main__":unittest.main()
