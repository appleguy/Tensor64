"""G3 private binary-to-DFS asset safety checks, no actual file data in Git."""
import json
from pathlib import Path
import tempfile
import unittest
from scripts.copy_real_g3_trained_asset import (
    copy_asset,EXPECTED_ASSET_BYTES,SCHEMA,EXPECTED_SOURCE_CK,
)
class TestCopyPrivateG3BundleToDFS(unittest.TestCase):
 def test_wrong_manifest_or_source_never_creates_dest(self):
  with tempfile.TemporaryDirectory() as base:
   d=Path(base);asset=d/"codesign_experts.bin"
   asset.write_bytes(b"tiny")
   meta=d/"manifest.json"
   target=d/"fsroot"/"codesign_experts.bin";target.parent.mkdir()
   j=dict(schema=SCHEMA,source_checkpoint_sha256=EXPECTED_SOURCE_CK,
      release_authorized=False,private_only=True,
      pack_format_incompatible_with_legacy_T64Q1PAK=True,
      G3_decoder_FP16_tile_scale_support_implemented=False,
      output_files_sha256={"codesign_experts.bin":"a"*64},
      output_files_bytes={"codesign_experts.bin":EXPECTED_ASSET_BYTES})
   meta.write_text(json.dumps(j))
   with self.assertRaises(RuntimeError):
    copy_asset(asset,meta,"a"*64,target)
   self.assertFalse(target.exists())
   j["schema"]="t64-old-q14-pack"
   meta.write_text(json.dumps(j))
   with self.assertRaises(RuntimeError):
    copy_asset(asset,meta,"a"*64,target)
   self.assertFalse(target.exists())
 def test_symlink_or_occupied_destination_rejected(self):
  with tempfile.TemporaryDirectory() as base:
   d=Path(base);(d/"fs").mkdir()
   asset=d/"codesign_experts.bin";asset.write_bytes(b"tiny")
   meta=d/"manifest.json";meta.write_text("{}")
   tgt=d/"fs"/"codesign_experts.bin";tgt.write_bytes(b"protected")
   with self.assertRaises(RuntimeError):
    copy_asset(asset,meta,"a"*64,tgt)
   self.assertEqual(tgt.read_bytes(),b"protected")
   tgt.unlink()
   asset.unlink();asset.symlink_to(meta)
   with self.assertRaises(RuntimeError):
    copy_asset(asset,meta,"a"*64,tgt)
   self.assertFalse(tgt.exists())
 def test_explicit_expected_sha_required(self):
  with tempfile.TemporaryDirectory() as d:
   root=Path(d);p=root/"codesign_experts.bin";p.write_bytes(b"fake")
   m=root/"manifest.json";m.write_text("{}")
   with self.assertRaises(RuntimeError):
    copy_asset(p,m,"invalid sha",root/"out.bin")
   self.assertFalse((root/"out.bin").exists())
if __name__=="__main__":unittest.main()
