#!/usr/bin/env python3
"""Export original SHA-pinned trained G3 checkpoint to physical N64 INT4 groups.

Private/offline staging only. Group bytes match existing SC64 physical
G3 codesign_experts.bin fixture geometry. This is a *weight-pack* with no
complete attention/FFN/KV decoder integration or native generated tok/s.
Source includes historical persona data; no new training or model release.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import struct
import numpy as np

G3_CONFIG={"vocab_size":8192,"d_model":512,"n_heads":8,"n_kv_heads":2,
           "head_dim":64,"n_groups":2,"n_physical_layers":2,"loops":3,
           "shared_ffn_hidden":2304,"kv_share_loops":True,
           "use_moe":False,"use_engram":False}
GROUP_BYTES=4227072
LAYER_BYTES=2113536
N_GROUPS=2
HEAD_BYTES=2113536
MATRIX_NAMES=("attn.q_proj","attn.k_proj","attn.v_proj","attn.o_proj",
              "shared_ffn.gate_proj","shared_ffn.up_proj","shared_ffn.down_proj")
EXPECTED_CK_SHA="13c532c851f14e82d7b1e96236f87b6ec91cf034c33186d926e1060a8657723c"
EXPECTED_TOKENIZER_SHA="1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66"
FP32_NORM_COUNT=(2*4+1)*512+12*512

def sha(p:Path)->str:
    h=hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda:f.read(4<<20),b""):
            h.update(chunk)
    return h.hexdigest()

def dims(name:str)->tuple[int,int]:
    if name in ("attn.q_proj","attn.o_proj"):return (512,512)
    if name in ("attn.k_proj","attn.v_proj"):return (128,512)
    if name in ("shared_ffn.gate_proj","shared_ffn.up_proj"):return (2304,512)
    if name=="shared_ffn.down_proj":return (512,2304)
    raise ValueError("unknown matrix: "+name)

def expected_b1_bytes(rows:int,cols:int)->int:
    if rows%8 or cols%64:raise ValueError("invalid tile shape")
    return rows*cols//2+(rows//8)*(cols//64)*2

def decode_cell(b:bytes,rows:int,cols:int,r:int,c:int)->float:
    """Independent decode of RSP-laned codes and proposed G3 BE FP16 scale."""
    if not (0<=r<rows and 0<=c<cols):raise IndexError
    rowtile,coltile=r//8,c//64
    group=(coltile*(rows//8)+rowtile)
    base=group*256
    j,lane=r%8,c%64//4
    # offset in 16-vector x 8-lane chunk
    word=struct.unpack_from(">H",b,base+2*(lane*8+j))[0]
    signed=((word>>(4*(c%4)))&15)-8
    meta=rows*cols//2+group*2
    scale=struct.unpack_from(">e",b,meta)[0]
    return signed * scale

def pack_int4_f16_tiles(src:np.ndarray)->bytes:
    """RSP b1 laned codes plus *one* IEEE BE FP16 scale per 8x64 tile.

    Q1's b1_q14 format stores two BE16 numbers (Q14+exponent); that uses
    4 B/tile and DOES NOT fit the physical G3 4,227,072 B group geometry.
    Here each scale is the exact train-time max(abs(tile))/7 rounded FP16;
    code lane arrangement stays identical, metadata format is new.
    """
    from experiments.t64_quality.export_n64 import quantize_tile_int4
    if src.ndim!=2 or not np.isfinite(src).all():
        raise ValueError("matrix must be finite and 2D")
    rows,cols=src.shape
    if rows%8 or cols%64:
        raise ValueError("tile dimensions must be 8x64")
    codes,_,_=quantize_tile_int4(src)
    tiles=src.reshape(rows//8,8,cols//64,64).swapaxes(1,2)
    scale=np.maximum(np.abs(tiles).max(axis=(2,3))/7.0,1e-8)
    be_half=scale.T.astype(">f2")
    if not np.isfinite(be_half.astype(np.float32)).all() or np.any(be_half==0):
        raise RuntimeError("FP16 tile scaling would saturate or underflow")
    out=codes+be_half.tobytes()
    if len(out)!=expected_b1_bytes(rows,cols):
        raise RuntimeError("G3 sparse INT4 layout size wrong")
    return out


def validate_quant_tile(packed:bytes,src:np.ndarray,*,matrix_key:str)->dict:
    rows,cols=src.shape
    if len(packed)!=expected_b1_bytes(rows,cols):
        raise ValueError("packed shape mismatch "+matrix_key)
    # Compare independently decoded positions with the train-time FP tile
    # fake quantizer. Binary16 tile scale rounds by <=1/1024 relative.
    samples=[(0,0),(0,63),(7,31),(rows//2,cols//2),(rows-1,cols-1)]
    errors=[]
    for r,c in samples:
        tile=src[(r//8)*8:(r//8+1)*8,(c//64)*64:(c//64+1)*64]
        scale=max(float(np.max(np.abs(tile)))/7.,1e-8)
        code=np.clip(np.round(float(src[r,c])/scale),-8.,7.)
        ideal=code*scale
        decoded=decode_cell(packed,rows,cols,r,c)
        # IEEE binary16 has <= 0.04883% rounding relative error for a
        # normal scale; add 2e-6 for host intermediate fp32 rounding.
        if not np.isfinite(decoded) or abs(decoded-ideal) > abs(ideal)*.00055+2e-6:
            raise RuntimeError(f"G3 FP16 tile parity failed {matrix_key}[{r},{c}] {decoded} vs {ideal}")
        errors.append(abs(decoded-ideal))
    return dict(sample_count=len(errors),max_abs_decoding_minus_FP_fake_quant=round(max(errors),10))

def check_checkpoint(ck:dict,receipt:dict)->dict:
    cfg=ck.get("arch_config")
    if not isinstance(cfg,dict) or any(cfg.get(k)!=v for k,v in G3_CONFIG.items()):
        raise RuntimeError("checkpoint is not historical dense G3 2x2x3 F2304")
    if (ck.get("arch")!="t64cs_hybrid" or ck.get("step")!=80000 or
        ck.get("tokens_seen")!=655360000 or ck.get("qat_enabled") is not True):
        raise RuntimeError("G3 checkpoint metadata unexpected")
    if receipt.get("final_sha256")!=EXPECTED_CK_SHA or receipt.get("state")!="COMPLETE":
        raise RuntimeError("input receipt not pinned or incomplete")
    if receipt.get("input_hashes",{}).get("tokenizer_sha256")!=EXPECTED_TOKENIZER_SHA:
        raise RuntimeError("input tokenizer SHA differs")
    if not receipt.get("private_only") or receipt.get("model_release_authorized") is not False:
        raise RuntimeError("historical G3 export is strictly private")
    state=ck.get("model_state_dict")
    if not isinstance(state,dict):raise RuntimeError("no model state")
    keys={"embedding.weight","final_norm.weight"}
    keys.update(f"step_embed.weight" for _ in range(1))
    for layer in range(4):
        keys.add(f"blocks.{layer}.attn_norm.weight")
        keys.add(f"blocks.{layer}.ffn_norm.weight")
        keys.update(f"blocks.{layer}.{mn}.weight" for mn in MATRIX_NAMES)
    if set(state)!=keys:
        raise RuntimeError(f"weight key schema changed, missing={keys-set(state)} extra={set(state)-keys}")
    return state

def export(checkpoint:Path,receipt_path:Path,output_dir:Path)->dict:
    if (not checkpoint.is_file() or checkpoint.is_symlink() or
        not receipt_path.is_file() or receipt_path.is_symlink()):
        raise RuntimeError("required checkpoint/receipt must be regular and present")
    if output_dir.exists() or output_dir.is_symlink() or not output_dir.parent.is_dir():
        raise FileExistsError("output directory must be new under existing private root")
    if sha(checkpoint)!=EXPECTED_CK_SHA:
        raise RuntimeError("input checkpoint SHA wrong; refusing weight export")
    receipt=json.loads(receipt_path.read_text(encoding="utf-8"))
    import torch
    ck=torch.load(checkpoint,map_location="cpu",weights_only=True)
    state=check_checkpoint(ck,receipt)
    for key,tensor in state.items():
        if not torch.isfinite(tensor).all():raise ValueError("NaN/Inf source tensor "+key)
    if tuple(state["embedding.weight"].shape)!=(8192,512):
        raise RuntimeError("unexpected tied vocabulary head")
    if tuple(state["step_embed.weight"].shape)!=(12,512):
        raise RuntimeError("unexpected recurrent step embeddings")
    # Verify tensor packing completely BEFORE creating a private output dir.
    blocks=[];matrix_receipts=[]
    for grp in range(2):
        group=bytearray()
        for layer in range(grp*2,(grp+1)*2):
            start=len(group)
            for mn in MATRIX_NAMES:
                key=f"blocks.{layer}.{mn}.weight"
                src=state[key].detach().cpu().float().numpy()
                if src.shape!=dims(mn):raise RuntimeError(f"bad {key}: {src.shape}")
                data=pack_int4_f16_tiles(src)
                parity=validate_quant_tile(data,src,matrix_key=key)
                matrix_receipts.append(dict(group=grp,layer=layer,key=key,
                     offset_within_group=len(group),packed_bytes=len(data),**parity))
                group.extend(data)
            if len(group)-start!=LAYER_BYTES:
                raise RuntimeError("G3 physical layer byte count changed")
        if len(group)!=GROUP_BYTES:
            raise RuntimeError("G3 physical group byte count changed")
        blocks.append(bytes(group))
    # This matches the physical probe's standalone PI asset size and lane
    # codes. It is NOT compatible with the legacy 4-byte-metadata Q1 format
    # and the native full grouped decoder needs FP16 scale decode support.
    packed=blocks[0]+blocks[1]
    if len(packed)!=2*GROUP_BYTES or blocks[0]==blocks[1]:
        raise RuntimeError("group data invalid")
    em=state["embedding.weight"].detach().cpu().float().numpy()
    head=pack_int4_f16_tiles(em)
    if len(head)!=HEAD_BYTES:raise RuntimeError("tied embedding/head byte geometry changed")
    meta=[]
    for layer in range(4):
        for norm in ("attn_norm","ffn_norm"):
            a=state[f"blocks.{layer}.{norm}.weight"].detach().cpu().float().numpy()
            if a.shape!=(512,):raise RuntimeError("norm geometry changed")
            meta.append(a)
    meta.append(state["final_norm.weight"].detach().cpu().float().numpy())
    steps=state["step_embed.weight"].detach().cpu().float().numpy()
    meta.extend(list(steps))
    aux=np.concatenate(meta).astype(">f4").tobytes()
    if len(aux)!=FP32_NORM_COUNT*4:
        raise RuntimeError("norm/recurrent embedding bytes changed")
    files={"codesign_experts.bin":packed,
           "tied_embedding_head_int4_fp16tile.bin":head,
           "norms_and_step_embeddings_fp32_be.bin":aux}
    hashes={name:hashlib.sha256(data).hexdigest() for name,data in files.items()}
    manifest=dict(schema="t64-private-trained-G3-2x2x3-physical-INT4-b1q14-group-pack-v1",
      source_checkpoint_sha256=EXPECTED_CK_SHA,source_receipt_sha256=sha(receipt_path),
      tokenizer_sha256=EXPECTED_TOKENIZER_SHA,
      source_model="historical-80k-G3-655360000-token-study",
      pack_format_incompatible_with_legacy_T64Q1PAK=True,
      G3_decoder_FP16_tile_scale_support_implemented=False,
      historical_training_has_2pct_persona=True,new_training_performed=False,
      training_persona_policy_applies_only_to_new_runs=True,
      release_authorized=False,private_only=True,
      generated_n64_rom=False,n64_console_accessed=False,
      full_autoregressive_decoder_integration_verified=False,
      real_n64_generated_tokens_per_second_verified=False,
      quantization="g3-int4-f16tile-v1: 8x64 signed INT4 codes; RSP16vectors x8lanes BE16 codes; one IEEE-754 binary16 BE scale per tile",
      group_count=2,physical_layers_per_group=2,recurrent_passes=3,
      effective_recurrent_steps=12,context_hot_KV_target=256,
      one_group_bytes=GROUP_BYTES,one_layer_bytes=LAYER_BYTES,
      packed_group_bytes=len(packed),tied_embedding_head_bytes=len(head),
      auxiliary_fp32_be_bytes=len(aux),
      output_files_sha256=hashes,output_files_bytes={k:len(v) for k,v in files.items()},
      matrix_layout=matrix_receipts)
    # New create-only directory after every source tensor and conversion has
    # been fully verified. No in-place archive or running ROM changes.
    output_dir.mkdir(exist_ok=False)
    for name,data in files.items():
        with (output_dir/name).open("xb") as f:f.write(data)
    with (output_dir/"manifest.json").open("x",encoding="utf8") as f:
        json.dump(manifest,f,sort_keys=True,indent=2);f.write("\n")
    for name in files:
        if sha(output_dir/name)!=hashes[name]:
            raise RuntimeError("private exported file readback SHA differs")
    print("REAL_G3_PRIVATE_GROUPS",output_dir,"bytes",len(packed),
          "sha256",hashes["codesign_experts.bin"],flush=True)
    return manifest

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--checkpoint",type=Path,required=True)
    a.add_argument("--receipt",type=Path,required=True)
    a.add_argument("--output-dir",type=Path,required=True)
    args=a.parse_args()
    export(args.checkpoint,args.receipt,args.output_dir)
if __name__=="__main__":main()
