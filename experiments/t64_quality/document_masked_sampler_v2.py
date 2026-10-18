#!/usr/bin/env python3
"""Document-aware, assistant-target-only sample loader for v2 private corpus.

Opt-in only; existing Tensor64 trainer remains unchanged. No cross-document
random windows, no user-turn prediction loss; assistant masks are carried
with tokens. This is a tested future training input, not an activated model.
"""
from __future__ import annotations
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
import torch

class DocumentMaskedSamplerV2:
 def __init__(self,root:Path,split:str,seq_len:int,mix:dict[str,float],
              eos_token_id:int=0,vocab_size:int=8192,seed:int=1996,
              family_roots:dict[str,Path]|None=None,left_ctx_len:int=2):
  # family_roots: optional {family: separate compiled root} so extra families (e.g. knowledge_v1
  # simplewiki/facts) can be mixed with the main root. Default None keeps single-root behaviour.
  if split not in ("train","val") or seq_len<8 or seq_len>4096:
   raise ValueError("invalid split or sequence length")
  if isinstance(left_ctx_len,bool) or not isinstance(left_ctx_len,int) or not 1<=left_ctx_len<=16:
   raise ValueError("invalid left_ctx_len")
  if root.is_symlink() or not root.is_dir():raise ValueError("invalid corpus root")
  self.eos=eos_token_id;self.vocab=vocab_size;self.seq_len=seq_len;self.left_ctx_len=left_ctx_len
  self.rng=np.random.default_rng(seed)
  self.tokens={};self.mask={};self.docs={}
  self.cumulative_starts={};self.total_starts={}
  self.names=[]
  self.family_roots=dict(family_roots or {})
  for family,share in mix.items():
   if share<=0:continue
   froot=self.family_roots.get(family,root)
   if froot.is_symlink() or not froot.is_dir():raise ValueError("invalid corpus root")
   b=froot/f"{split}_{family}.bin"
   mask=froot/f"{split}_{family}.assistant_mask.bin"
   spans=froot/f"{split}_{family}.doc_spans.jsonl"
   if (any(not p.is_file() or p.is_symlink() for p in (b,mask,spans))
       or b.stat().st_size!=mask.stat().st_size*2):
    raise ValueError("token/mask/span bytes mismatch: "+family)
   a=np.memmap(b,dtype=np.uint16,mode="r")
   m=np.memmap(mask,dtype=np.uint8,mode="r")
   entries=[json.loads(row) for row in spans.read_text().splitlines() if row]
   valid=[]
   last=0
   for j in entries:
    a0,a1=int(j["start"]),int(j["end"])
    if a0!=last or not a0<a1<=len(a):
     raise ValueError("document boundaries corrupt or out of order")
    if j["assistant_target_tokens"]!=int(np.count_nonzero(m[a0:a1])):
     raise ValueError("source assistant mask count mismatches spans")
    if a1-a0>=2 and j["assistant_target_tokens"]>0:
     valid.append((a0,a1))
    last=a1
   if last!=len(a):
    raise ValueError("document index does not cover source data")
   if not valid:
    raise ValueError("no trainable document spans: "+family)
   self.tokens[family]=a;self.mask[family]=m;self.docs[family]=valid
   # Uniform over valid token start positions, not uniformly over documents.
   # This prevents short documents being replayed as often as enormous documents.
   lengths=np.asarray([hi-lo-1 for lo,hi in valid],dtype=np.int64)
   self.cumulative_starts[family]=np.cumsum(lengths,dtype=np.int64)
   self.total_starts[family]=int(self.cumulative_starts[family][-1])
   self.names.append(family)
  if not self.names:raise ValueError("empty training mixture")
  weight=np.array([mix[k] for k in self.names],dtype=np.float64)
  self.probs=weight/weight.sum()

 def batch(self,batch_size:int,device:torch.device,rank:int=0,world_size:int=1):
  if batch_size<1:raise ValueError("invalid batch size")
  if world_size<1 or not 0<=rank<world_size:raise ValueError("invalid distributed sampler rank/world size")
  L=self.seq_len+1
  tokens=np.full((batch_size,L),self.eos,dtype=np.int64)
  left=np.full((batch_size,self.left_ctx_len),self.vocab,dtype=np.int64)
  targets=np.full((batch_size,self.seq_len),-100,dtype=np.int64)
  valid_count=0
  source=self.rng.choice(len(self.names),size=batch_size,p=self.probs)
  for ix,choice in enumerate(source):
   family=self.names[int(choice)]
   data=self.tokens[family];m=self.mask[family]
   spans=self.docs[family]
   found=False
   for attempt in range(64):
    if world_size==1:
     draw=int(self.rng.integers(0,self.total_starts[family]))
    else:
     n_rank_starts=max(0,(self.total_starts[family]+world_size-1-rank)//world_size)
     if not n_rank_starts:raise RuntimeError("family has no eligible sample starts for this DDP rank: "+family)
     draw=rank+world_size*int(self.rng.integers(0,n_rank_starts))
    index=int(np.searchsorted(self.cumulative_starts[family],draw,side="right"))
    lo,hi=spans[index]
    previous=int(self.cumulative_starts[family][index-1]) if index else 0
    start=lo+(draw-previous)
    stop=min(hi,start+L)
    positions=np.asarray(data[start:stop],dtype=np.int64)
    if len(positions)<2:continue
    label_mask=np.asarray(m[start+1:stop],dtype=bool)
    if not np.any(label_mask):continue
    tokens[ix,:len(positions)]=positions
    avail=min(self.left_ctx_len,start-lo)
    if avail>0:left[ix,self.left_ctx_len-avail:]=data[start-avail:start].astype(np.int64)
    # Left-padded by vocab_size sentinel so Engram never crosses documents.
    raw=np.asarray(data[start+1:stop],dtype=np.int64)
    targets[ix,:len(raw)]=np.where(label_mask,raw,-100)
    valid_count+=int(np.sum(label_mask))
    found=True
    break
   if not found:raise RuntimeError("could not find masked assistant labels")
  if int(np.max(tokens))>=self.vocab or np.any((targets>=self.vocab)&(targets!=-100)):
   raise ValueError("invalid token in v2 corpus")
  # Always synchronous because temporary NumPy-owned host buffers cannot
  # be safely reused before the GPU has consumed them. This is conservative
  # for CUDA too; optimize later with explicitly pinned persistent slabs.
  T=torch.from_numpy(tokens).to(device,non_blocking=False)
  Y=torch.from_numpy(targets).to(device,non_blocking=False)
  C=torch.from_numpy(left).to(device,non_blocking=False)
  return T[:,:-1],Y,C,valid_count

def masked_next_token_nll(logits:torch.Tensor,y:torch.Tensor)->torch.Tensor:
 if logits.shape[:2]!=y.shape or y.dtype!=torch.long:
  raise ValueError("logit/label geometry mismatch")
 if not torch.any(y!=-100):
  raise ValueError("no assistant/LM targets in batch")
 return torch.nn.functional.cross_entropy(
   logits.float().reshape(-1,logits.shape[-1]),y.reshape(-1),ignore_index=-100)
