#!/usr/bin/env python3
"""Fail-closed private G3 FP16tile model asset to fresh N64 build DFS root.

NEVER accesses the console or modifies the source pack. The packed binary
must match a SHA-pinned v2 G3 bundle manifest. Existing DFS synthetic paths
are unchanged unless MODEL_GROUPED_TRAINED_I4=1 is explicitly supplied.
"""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path

EXPECTED_SOURCE_CK="13c532c851f14e82d7b1e96236f87b6ec91cf034c33186d926e1060a8657723c"
SCHEMA="t64-private-trained-G3-2x2x3-INT4-FP16tile-group-pack-v2"
EXPECTED_ASSET_BYTES=8454144

def sha(path):
 h=hashlib.sha256()
 with path.open("rb") as f:
  for b in iter(lambda:f.read(4<<20),b""):h.update(b)
 return h.hexdigest()

def copy_asset(asset:Path,manifest_path:Path,expected_sha:str,dest:Path)->dict:
 if (not asset.is_file() or not manifest_path.is_file()
     or asset.is_symlink() or manifest_path.is_symlink()
     or not dest.parent.is_dir() or dest.is_symlink() or dest.exists()):
  raise RuntimeError("source must be a normal private file; destination is create-only")
 if len(expected_sha)!=64 or any(c not in "0123456789abcdef" for c in expected_sha):
  raise RuntimeError("explicit expected SHA256 is required")
 j=json.loads(manifest_path.read_text(encoding="utf8"))
 if (j.get("schema")!=SCHEMA or
     j.get("source_checkpoint_sha256")!=EXPECTED_SOURCE_CK or
     j.get("release_authorized") is not False or
     j.get("private_only") is not True or
     j.get("pack_format_incompatible_with_legacy_T64Q1PAK") is not True or
     j.get("G3_decoder_FP16_tile_scale_support_implemented") is not False or
     j.get("output_files_sha256",{}).get(asset.name)!=expected_sha or
     j.get("output_files_bytes",{}).get(asset.name)!=EXPECTED_ASSET_BYTES or
     asset.name!="codesign_experts.bin" or
     asset.stat().st_size!=EXPECTED_ASSET_BYTES or
     sha(asset)!=expected_sha):
  raise RuntimeError("trained G3 input asset failed strict v2 source/size/SHA checks")
 try:
  with asset.open("rb") as input_file,dest.open("xb") as output_file:
   for chunk in iter(lambda:input_file.read(4<<20),b""):
    output_file.write(chunk)
  if dest.stat().st_size!=EXPECTED_ASSET_BYTES or sha(dest)!=expected_sha:
   raise RuntimeError("compiled DFS copy checksum failed")
 except BaseException:
  if dest.is_file():dest.unlink()
  raise
 return dict(schema="t64-private-trained-G3-DFS-asset-copy-v1",
   source_checkpoint_sha256=EXPECTED_SOURCE_CK,
   source_model_group_pack_sha256=expected_sha,
   copied_bytes=EXPECTED_ASSET_BYTES,
   physical_ROM_generated=False,N64_console_accessed=False,
   actual_grouped_model_generated_tokens_per_second_verified=False,
   release_authorized=False)
def main():
 ap=argparse.ArgumentParser(description=__doc__)
 ap.add_argument("--asset",type=Path,required=True)
 ap.add_argument("--manifest",type=Path,required=True)
 ap.add_argument("--expected-sha256",required=True)
 ap.add_argument("--dest",type=Path,required=True)
 a=ap.parse_args()
 print(json.dumps(copy_asset(a.asset,a.manifest,a.expected_sha256,a.dest),sort_keys=True))
if __name__=="__main__":main()
