#!/usr/bin/env python3
"""Opt-in source-verified v2 document/masked sampler adapter for native Windows CUDA.
Does not launch a trainer or touch historical checkpoints.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from .document_masked_sampler_v2 import DocumentMaskedSamplerV2

def sha256(path:Path)->str:
 h=hashlib.sha256()
 with path.open("rb") as f:
  for block in iter(lambda:f.read(4*1024*1024),b""):h.update(block)
 return h.hexdigest()

def verify_compiled_v2(root:Path,tokenizer_json:Path)->str:
 """Fail closed on incomplete or mutated binary corpus before launching training."""
 p=root/"build_manifest.json"
 if not p.is_file() or p.is_symlink():raise ValueError("missing immutable compiled v2 manifest")
 m=json.loads(p.read_text())
 if m.get("schema")!="t64-private-document-disjoint-corpus-v2":raise ValueError("bad v2 schema")
 if m.get("source_group_split_verified") is not True:
  raise ValueError("v2 source-group disjoint validation not verified")
 if m.get("tokenizer_sha256")!=sha256(tokenizer_json):
  raise ValueError("v2 tokenizer SHA mismatch")
 if m.get("training_tokenizer_changed") is not False:raise ValueError("v2 tokenizer was modified")
 if m.get("near_duplicate_or_source_family_overlap_certified") is not False:
  raise ValueError("unexpected near-duplicate certification in source receipt")
 for name,metadata in m["files"].items():
  if "/" in name or "\\" in name or name in (".",".."):
   raise ValueError("unsafe v2 file name")
  f=root/name
  if not f.is_file() or f.is_symlink() or f.stat().st_size!=metadata["bytes"] or sha256(f)!=metadata["sha256"]:
   raise ValueError("v2 corpus corrupt: "+name)
 return sha256(p)

def verify_superset_root(root:Path,tokenizer_json:Path,
                        expected_locked_eval_fixture_sha256:str|None=None)->str:
 """Fail closed on an immutable, pretrain-only document superset root."""
 root=Path(root)
 if root.is_symlink() or not root.is_dir():raise ValueError("invalid superset corpus root")
 p=root/"build_manifest.json"
 if not p.is_file() or p.is_symlink():raise ValueError("missing immutable superset root manifest")
 try:m=json.loads(p.read_text(encoding="utf-8"))
 except Exception as exc:raise ValueError("invalid superset root manifest") from exc
 if not isinstance(m,dict) or m.get("schema")!="t64-document-superset-root-v1":
  raise ValueError("bad superset root schema")
 if m.get("pretrain_only") is not True:raise ValueError("superset root is not certified pretrain_only")
 if expected_locked_eval_fixture_sha256 is not None:
  locked=m.get("locked_eval")
  if (not isinstance(locked,dict) or
      locked.get("eval_fixture_sha256")!=expected_locked_eval_fixture_sha256):
   raise ValueError("superset root locked-eval fixture SHA mismatch")
 tokenizer=m.get("tokenizer")
 if not isinstance(tokenizer,dict) or tokenizer.get("sha256")!=sha256(tokenizer_json):
  raise ValueError("superset root tokenizer SHA mismatch")
 files=m.get("files")
 if not isinstance(files,dict) or not files:raise ValueError("superset root manifest has no files")
 root_real=root.resolve()
 for name,metadata in files.items():
  if not isinstance(name,str) or not name or "\\" in name:
   raise ValueError("unsafe superset root file name")
  relative=Path(name)
  if relative.is_absolute() or any(part in ("", ".", "..") for part in relative.parts):
   raise ValueError("unsafe superset root file name")
  f=root/relative
  cursor=root
  for part in relative.parts:
   cursor=cursor/part
   if cursor.is_symlink():raise ValueError("symlink in superset root file path: "+name)
  if not f.is_file() or not f.resolve().is_relative_to(root_real):
   raise ValueError("missing or escaped superset root file: "+name)
  if isinstance(metadata,str):
   expected_sha=metadata;expected_bytes=None
  elif isinstance(metadata,dict):
   expected_sha=metadata.get("sha256");expected_bytes=metadata.get("bytes")
  else:
   raise ValueError("invalid superset root file receipt: "+name)
  if (not isinstance(expected_sha,str) or len(expected_sha)!=64 or
      any(c not in "0123456789abcdef" for c in expected_sha) or
      expected_bytes is not None and (isinstance(expected_bytes,bool) or not isinstance(expected_bytes,int) or expected_bytes<0) or
      expected_bytes is not None and f.stat().st_size!=expected_bytes or sha256(f)!=expected_sha):
   raise ValueError("superset root file corrupt: "+name)
 return sha256(p)

class V2TrainerSamplerAdapter:
 def __init__(self,root:Path,seq_len:int,mix:dict[str,float],eos_id:int,vocab_size:int,seed:int,exclusions=None,family_roots=None,left_ctx_len:int=2,view_indices_train=None,view_indices_val=None):
  # Keep pretraining and instruction SFT in separate explicitly selected runs.
  enabled={k:v for k,v in mix.items() if v>0}
  if "dialogue" in enabled and len(enabled)>1:
   raise ValueError("v2 dialogue SFT may not mix with pretraining families")
  self.root=root;self.seq_len=seq_len;self.mix=enabled;self.seed=seed
  self.eos_id=eos_id;self.vocab_size=vocab_size;self.left_ctx_len=left_ctx_len
  self.exclusions=exclusions;self.exclusion_stats={}
  self.family_roots=dict(family_roots or {})
  self.view_indices_train={name:Path(path) for name,path in (view_indices_train or {}).items()}
  self.view_indices_val={name:Path(path) for name,path in (view_indices_val or {}).items()}
  lkw={"left_ctx_len":left_ctx_len} if left_ctx_len!=2 else {}
  if exclusions is not None:
   from .locked_eval_exclusion_sampler_v1 import build_eval_disjoint_sampler
   self.train,self.exclusion_stats["train"]=build_eval_disjoint_sampler(
    root,"train",seq_len,enabled,eos_id,vocab_size,seed,exclusions,family_roots=self.family_roots,
    view_indices=self.view_indices_train or None,**lkw)
   self.exclusion_stats["train"]={k:v for k,v in self.exclusion_stats["train"].items()}
  else:
   self.train=DocumentMaskedSamplerV2(root,"train",seq_len,enabled,eos_id,vocab_size,seed,
                                      **({"view_indices":self.view_indices_train} if self.view_indices_train else {}),**lkw)
  self.val={k:True for k in enabled}
 def batch(self,batch_size:int,device:torch.device,rank:int=0,world_size:int=1):
  x,y,left,_=self.train.batch(batch_size,device,rank=rank,world_size=world_size)
  return x,y,left
 def state(self):
  return self.train.rng.bit_generator.state
 def set_state(self,state):
  self.train.rng.bit_generator.state=state
 def val_batches(self,name:str,n_seqs:int,batch_size:int,device:torch.device):
  if name not in self.val:raise ValueError("unknown val family")
  salt=sum((i+1)*v for i,v in enumerate(name.encode()))
  lkw={"left_ctx_len":self.left_ctx_len} if self.left_ctx_len!=2 else {}
  if self.exclusions is not None:
   from .locked_eval_exclusion_sampler_v1 import build_eval_disjoint_sampler
   val,vstats=build_eval_disjoint_sampler(self.root,"val",self.seq_len,{name:1.0},
              self.eos_id,self.vocab_size,self.seed+salt,self.exclusions,family_roots=self.family_roots,
              view_indices=({name:self.view_indices_val[name]} if name in self.view_indices_val else None),**lkw)
   self.exclusion_stats.setdefault("val",{}).update(vstats)
  else:
   val=DocumentMaskedSamplerV2(self.root,"val",self.seq_len,{name:1.0},
              self.eos_id,self.vocab_size,self.seed+salt,family_roots=self.family_roots,
              **({"view_indices":{name:self.view_indices_val[name]}} if name in self.view_indices_val else {}),**lkw)
  for i in range(0,n_seqs,batch_size):
   x,y,left,_=val.batch(min(batch_size,n_seqs-i),device)
   yield x,y,left

def resolve_extra_roots(roots,tokenizer_json:Path,main_families=("general","stories","reasoning","dialogue")):
 """Verify extra compiled roots (fail closed) and map family -> (root, manifest, receipt_sha).

 Each extra root must be a t64 v2 compiled corpus whose manifest declares `english_only_no_code_screen: true`;
 family names may not collide with the main families or with each other."""
 out={}
 for r in roots or []:
  r=Path(r)
  receipt_sha=verify_compiled_v2(r,tokenizer_json)
  m=json.loads((r/"build_manifest.json").read_text())
  if m.get("english_only_no_code_screen") is not True:
   raise ValueError("extra corpus root lacks english_only_no_code_screen: "+str(r))
  fams=sorted({k.split(":")[0] for k in m["token_counts"]})
  for f in fams:
   if f in main_families or f in out:raise ValueError("extra corpus family collides: "+f)
   out[f]=(r,m,receipt_sha)
 return out
