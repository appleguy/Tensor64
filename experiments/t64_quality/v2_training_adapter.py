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

class ByteMatchedDocumentOrderSampler:
 """One-pass, byte-matched training order emitted by the tokenizer comparison builder."""
 def __init__(self,root:Path,seq_len:int,mix:dict[str,float],eos_id:int,vocab_size:int,left_ctx_len:int=2,exclusions=None,family_roots=None):
  import numpy as np
  if root.is_symlink() or not root.is_dir():raise ValueError("invalid byte-matched corpus root")
  self.root=Path(root);self.family_roots=dict(family_roots or {})
  self.seq_len=seq_len;self.eos=eos_id;self.vocab=vocab_size
  self.left_ctx_len=left_ctx_len;self.is_byte_matched_order=True
  self.tokens={};self.docs={};self.names=[]
  for family,share in mix.items():
   if share<=0:continue
   froot=Path(self.family_roots.get(family,self.root))
   token_path=froot/f"train_{family}.bin"
   spans_path=froot/f"train_{family}.doc_spans.jsonl"
   mask_path=froot/f"train_{family}.assistant_mask.bin"
   if (not token_path.is_file() or token_path.is_symlink() or token_path.stat().st_size%2 or
       not spans_path.is_file() or spans_path.is_symlink() or mask_path.exists() or mask_path.is_symlink()):
    raise ValueError("invalid byte-matched pretrain family files: "+family)
   data=np.memmap(token_path,dtype="<u2",mode="r")
   spans=[];last=0
   with spans_path.open(encoding="utf-8") as stream:
    for line in stream:
     if not line.strip():continue
     row=json.loads(line);lo,hi=int(row["start"]),int(row["end"])
     if lo!=last or hi<=lo or len(row.get("sha256",""))!=64:
      raise ValueError("invalid byte-matched span index: "+family)
     spans.append((lo,hi,row["sha256"],int(row.get("utf8_bytes",0))))
     last=hi
   if last!=len(data) or not spans:raise ValueError("byte-matched spans do not cover tokens: "+family)
   self.tokens[family]=data;self.docs[family]=spans;self.names.append(family)
  if not self.names:raise ValueError("empty byte-matched mixture")
  order_path=self.root/"training_order.jsonl"
  if not order_path.is_file() or order_path.is_symlink():raise ValueError("missing deterministic training order")
  self.order=[];seen={name:set() for name in self.names};self.total_bytes=0;self.total_tokens=0
  banned={fam:set(shas) for fam,shas in (exclusions or {}).get("train",{}).items()}  # hoisted: was rebuilt per order row
  with order_path.open(encoding="utf-8") as stream:
   for line in stream:
    if not line.strip():continue
    row=json.loads(line);family=row.get("family");ordinal=row.get("ordinal")
    if family not in self.docs or type(ordinal) is not int or not 0<=ordinal<len(self.docs[family]):
     raise ValueError("invalid deterministic training-order row")
    lo,hi,digest,byte_len=self.docs[family][ordinal]
    if row.get("sha256")!=digest or row.get("utf8_bytes")!=byte_len or ordinal in seen[family]:
     raise ValueError("training order does not match document spans")
    if digest in banned.get(family,()):
     raise ValueError("training order contains an excluded document")
    seen[family].add(ordinal);self.order.append((family,ordinal))
    self.total_bytes+=byte_len;self.total_tokens+=hi-lo
  if any(len(seen[name])!=len(self.docs[name]) for name in self.names):
   raise ValueError("deterministic training order must cover every train document exactly once")
  self.order_index=0;self.token_offset=0;self.samples_consumed=0;self.last_active=None
  self.sample_count=sum(max(0,(hi-lo-1+self.seq_len-1)//self.seq_len)
                        for name in self.names for lo,hi,_,_ in self.docs[name])

 def state(self):
  return {"kind":"byte_matched_document_order_v1","order_index":self.order_index,
          "token_offset":self.token_offset,"samples_consumed":self.samples_consumed}

 def set_state(self,state):
  if not isinstance(state,dict) or state.get("kind")!="byte_matched_document_order_v1":
   raise ValueError("checkpoint sampler state does not match byte-matched order mode")
  order_index=int(state["order_index"]);token_offset=int(state["token_offset"]);samples=int(state["samples_consumed"])
  if not 0<=order_index<=len(self.order) or token_offset<0 or samples<0:
   raise ValueError("invalid byte-matched sampler cursor")
  self.order_index=order_index;self.token_offset=token_offset;self.samples_consumed=samples

 def batch(self,batch_size:int,device:torch.device,rank:int=0,world_size:int=1):
  import numpy as np
  if batch_size<1 or rank!=0 or world_size!=1:
   raise ValueError("byte-matched document order currently requires single-rank training")
  L=self.seq_len+1
  inputs=np.full((batch_size,self.seq_len),self.eos,dtype=np.int64)
  targets=np.full((batch_size,self.seq_len),-100,dtype=np.int64)
  left=np.full((batch_size,self.left_ctx_len),self.vocab,dtype=np.int64)
  valid=0
  for row_ix in range(batch_size):
   while self.order_index<len(self.order):
    family,ordinal=self.order[self.order_index]
    lo,hi,_,_=self.docs[family][ordinal]
    data=self.tokens[family]
    start=self.token_offset
    if start>=hi-lo-1:
     self.order_index+=1;self.token_offset=0;continue
    stop=min(hi-lo,start+L)
    positions=np.asarray(data[lo+start:lo+stop],dtype=np.int64)
    if len(positions)<2:
     self.order_index+=1;self.token_offset=0;continue
    inputs[row_ix,:len(positions)-1]=positions[:-1]
    targets[row_ix,:len(positions)-1]=positions[1:]
    if start:
     ctx_lo=max(0,start-self.left_ctx_len)
     ctx=np.asarray(data[lo+ctx_lo:lo+start],dtype=np.int64)
     left[row_ix,self.left_ctx_len-len(ctx):]=ctx
    valid+=len(positions)-1
    self.token_offset+=self.seq_len
    self.samples_consumed+=1
    self.last_active=(inputs[row_ix].copy(),targets[row_ix].copy(),left[row_ix].copy())
    break
   # Exhausted rows are masked. The trainer skips empty microbatches.
  if int(inputs.max())>=self.vocab or np.any((targets>=self.vocab)&(targets!=-100)):
   raise ValueError("invalid token in byte-matched corpus")
  return (torch.from_numpy(inputs).to(device,non_blocking=False),
          torch.from_numpy(targets).to(device,non_blocking=False),
          torch.from_numpy(left).to(device,non_blocking=False),valid)


class V2TrainerSamplerAdapter:
 def __init__(self,root:Path,seq_len:int,mix:dict[str,float],eos_id:int,vocab_size:int,seed:int,exclusions=None,family_roots=None,left_ctx_len:int=2,view_indices_train=None,view_indices_val=None,training_order_path:Path|None=None):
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
  if training_order_path is not None:
   if Path(training_order_path).resolve()!= (Path(root)/"training_order.jsonl").resolve():
    raise ValueError("training order must be stored inside its compiled corpus root")
   self.train=ByteMatchedDocumentOrderSampler(root,seq_len,enabled,eos_id,vocab_size,
                                               left_ctx_len,exclusions=exclusions,
                                               family_roots=self.family_roots)
   manifest=json.loads((Path(root)/"build_manifest.json").read_text(encoding="utf-8"))
   excluded=int(manifest.get("locked_eval_docs_excluded",0))+int(manifest.get("policy_docs_excluded",0))
   self.exclusion_stats["train"]={"general":{"documents_excluded":excluded}}
  elif exclusions is not None:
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
  if hasattr(self.train,"state"):return self.train.state()
  return self.train.rng.bit_generator.state
 def set_state(self,state):
  if hasattr(self.train,"set_state"):return self.train.set_state(state)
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
