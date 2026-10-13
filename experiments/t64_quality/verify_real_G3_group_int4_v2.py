#!/usr/bin/env python3
"""Independent readback of private trained G3 FP16-tile N64 INT4 export.

SHA all output files, validate 28 matrix boundaries/keys, independently
decode tiled INT4 values against the immutable historical FP32 checkpoint,
and compare auxiliary FP32 vectors byte for byte. Read-only CPU only.
"""
from __future__ import annotations
import argparse,hashlib,json,struct
from pathlib import Path
import numpy as np

SCHEMA="t64-private-trained-G3-2x2x3-INT4-FP16tile-group-pack-v2"
SOURCE_SHA="13c532c851f14e82d7b1e96236f87b6ec91cf034c33186d926e1060a8657723c"
MATS=("attn.q_proj","attn.k_proj","attn.v_proj","attn.o_proj",
      "shared_ffn.gate_proj","shared_ffn.up_proj","shared_ffn.down_proj")
ROWS_COLS=((512,512),(128,512),(128,512),(512,512),(2304,512),(2304,512),(512,2304))
GROUP_BYTES=4227072
LAYER_BYTES=2113536
HEAD_BYTES=2113536

def sha(p):
 h=hashlib.sha256()
 with p.open("rb") as f:
  for chunk in iter(lambda:f.read(4<<20),b""):h.update(chunk)
 return h.hexdigest()

def check_int4_f16_segment(data:memoryview,shape:tuple[int,int],w:np.ndarray,
                           seed:int)->tuple[int,float]:
 rows,cols=shape
 codes_bytes=rows*cols//2
 meta_bytes=rows*cols//512*2
 if len(data)!=codes_bytes+meta_bytes or w.shape!=(rows,cols):
  raise RuntimeError("independent packed geometry mismatch")
 scales=np.frombuffer(data[codes_bytes:],dtype=">f2")
 if (not len(scales)==rows*cols//512 or
     not np.isfinite(scales).all() or not np.all(scales>0)):
  raise RuntimeError("FP16 tile metadata underflowed, saturated or malformed")
 rng=np.random.default_rng(seed)
 test={(0,0),(0,cols-1),(rows-1,cols-1),(rows//2,cols//2)}
 for _ in range(48):
  test.add((int(rng.integers(rows)),int(rng.integers(cols))))
 max_error=0.
 for row,col in sorted(test):
  tile=(col//64)*(rows//8)+(row//8)
  word_offset=tile*256+2*(((col%64)//4)*8+(row%8))
  word=struct.unpack_from(">H",data,word_offset)[0]
  code=int((word>>(4*(col%4)))&15)-8
  sub=w[(row//8)*8:(row//8+1)*8,(col//64)*64:(col//64+1)*64]
  unrounded_scale=max(float(np.max(np.abs(sub)))/7.0,1e-8)
  original_code=int(np.clip(np.round(float(w[row,col])/unrounded_scale),-8,7))
  if code!=original_code:
   raise RuntimeError("INT4 RSP lane nibble differs from actual model QAT")
  decoded=code*float(scales[tile])
  ideal=original_code*unrounded_scale
  delta=abs(decoded-ideal)
  if delta>abs(ideal)*.00055+2e-6:
   raise RuntimeError("FP16 scale rounding exceeds provable model tolerance")
  max_error=max(delta,max_error)
 return len(test),max_error

def verify(bundle:Path,source:Path,receipt_path:Path)->dict:
 for p in (bundle,source,receipt_path):
  if not p.exists() or p.is_symlink():raise RuntimeError("missing or symlink path")
 if sha(source)!=SOURCE_SHA:
  raise RuntimeError("historical G3 checkpoint SHA mismatch")
 receipt=json.loads(receipt_path.read_text())
 if (receipt.get("final_sha256")!=SOURCE_SHA or receipt.get("state")!="COMPLETE" or
     receipt.get("private_only") is not True):
  raise RuntimeError("original train receipt absent or unauthorized")
 manifest_path=bundle/"manifest.json"
 manifest=json.loads(manifest_path.read_text())
 if manifest.get("schema")!=SCHEMA or manifest.get("source_checkpoint_sha256")!=SOURCE_SHA:
  raise RuntimeError("G3 pack format incorrectly labeled or source altered")
 if (manifest.get("quantization") !=
       "g3-int4-f16tile-v1: 8x64 signed INT4 codes; RSP16vectors x8lanes BE16 codes; one IEEE-754 binary16 BE scale per tile" or
       manifest.get("pack_format_incompatible_with_legacy_T64Q1PAK") is not True or
       manifest.get("G3_decoder_FP16_tile_scale_support_implemented") is not False or
       manifest.get("release_authorized") is not False):
  raise RuntimeError("unsafe G3 binary format or release metadata")
 names={"codesign_experts.bin":2*GROUP_BYTES,
        "tied_embedding_head_int4_fp16tile.bin":HEAD_BYTES,
        "norms_and_step_embeddings_fp32_be.bin":43008}
 for key,expected_bytes in names.items():
  p=bundle/key
  if not p.is_file() or p.is_symlink() or p.stat().st_size!=expected_bytes:
   raise RuntimeError("invalid packed file "+key)
  if (manifest["output_files_bytes"].get(key)!=expected_bytes or
       manifest["output_files_sha256"].get(key)!=sha(p)):
   raise RuntimeError("pack SHA/size does not match export receipt")
 if len(manifest.get("matrix_layout",[]))!=28:raise RuntimeError("missing packed matrix")
 import torch
 ck=torch.load(source,map_location="cpu",weights_only=True)
 model=ck["model_state_dict"]
 asset=(bundle/"codesign_experts.bin").read_bytes()
 head=(bundle/"tied_embedding_head_int4_fp16tile.bin").read_bytes()
 parsed=[];positions=[0,0];samples=0;worst=0.
 for grp in range(2):
  for layer in range(grp*2,grp*2+2):
   for name,shape in zip(MATS,ROWS_COLS):
    expected_key=f"blocks.{layer}.{name}.weight"
    entry=manifest["matrix_layout"][len(parsed)]
    length=shape[0]*shape[1]//2+shape[0]*shape[1]//512*2
    if (entry.get("group")!=grp or entry.get("layer")!=layer or
        entry.get("key")!=expected_key or
        entry.get("offset_within_group")!=positions[grp] or
        entry.get("packed_bytes")!=length):
     raise RuntimeError("matrix offset or shape not monotonic and exact")
    start=grp*GROUP_BYTES+positions[grp]
    segment=memoryview(asset)[start:start+length]
    count,error=check_int4_f16_segment(segment,shape,
                        model[expected_key].detach().float().numpy(),
                        seed=1996+len(parsed))
    samples+=count;worst=max(worst,error)
    positions[grp]+=length
    parsed.append(expected_key)
 if positions!=[GROUP_BYTES,GROUP_BYTES]:
  raise RuntimeError("trained group layout has holes or overruns")
 n,e=check_int4_f16_segment(memoryview(head),(8192,512),
                            model["embedding.weight"].detach().float().numpy(),777)
 samples+=n;worst=max(worst,e)
 meta=[]
 for layer in range(4):
  for norm in ("attn_norm","ffn_norm"):
   meta.append(model[f"blocks.{layer}.{norm}.weight"].detach().float().numpy())
 meta.append(model["final_norm.weight"].detach().float().numpy())
 meta.extend(list(model["step_embed.weight"].detach().float().numpy()))
 expected_aux=np.concatenate(meta).astype(">f4").tobytes()
 if expected_aux!=(bundle/"norms_and_step_embeddings_fp32_be.bin").read_bytes():
  raise RuntimeError("norm/step embeddings byte mismatch against checkpoint")
 return dict(schema="t64-independent-private-trained-G3-FP16tile-pack-readback-v1",
   historical_checkpoint_sha256=SOURCE_SHA,
   bundle_manifest_sha256=sha(manifest_path),
   packed_group_asset_sha256=sha(bundle/"codesign_experts.bin"),
   independently_verified_exact_28_trained_core_matrices=True,
   verified_group_size=GROUP_BYTES,groups=2,
   verified_tied_embedding_shape=[8192,512],
   independently_checked_quantized_cells=samples,
   max_absolute_half_scale_roundoff=round(worst,9),
   auxiliary_norm_and_step_embeddings_FP32_bitwise_identical=True,
   original_checkpoint_training_had_persona=True,
   new_training_performed=False,model_release_authorized=False,
   actual_n64_rom_generated=False,physical_n64_console_accessed=False,
   full_grouped_decoder_native_generated_tok_per_s_measured=False)

def main():
 ap=argparse.ArgumentParser()
 ap.add_argument("--bundle",type=Path,required=True)
 ap.add_argument("--checkpoint",type=Path,required=True)
 ap.add_argument("--receipt",type=Path,required=True)
 ap.add_argument("--out",type=Path,required=True)
 a=ap.parse_args()
 if a.out.exists() or a.out.is_symlink():raise FileExistsError("readback report must be create-only")
 report=verify(a.bundle,a.checkpoint,a.receipt)
 with a.out.open("x") as f:json.dump(report,f,sort_keys=True,indent=2);f.write("\n")
 print("INDEPENDENT_G3_PACK_SHA_AND_QUANT_READBACK_PASSED",report,flush=True)
if __name__=="__main__":main()
