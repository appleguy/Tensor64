#!/usr/bin/env python3
"""Document-aware, assistant-target-only sample loader for v2 private corpus.

Opt-in only; existing Tensor64 trainer remains unchanged. No cross-document
random windows, no user-turn prediction loss; assistant masks are carried
with tokens. This is a tested future training input, not an activated model.
"""
from __future__ import annotations
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np
import torch


class BinarySpanIndex:
 """Small view over row-aligned, memory-mapped document offsets."""
 def __init__(self,starts,lengths):
  self.starts=starts;self.lengths=lengths
 def __len__(self):return len(self.starts)
 def __getitem__(self,index):
  start=int(self.starts[index])
  return start,start+int(self.lengths[index])


class SelectedBinarySpanIndex:
 """View-local ordinal list over a shared memory-mapped span index."""
 def __init__(self,base,ordinals):
  self.base=base;self.ordinals=ordinals
  self.starts=base.starts;self.lengths=base.lengths
 def __len__(self):return len(self.ordinals)
 def __getitem__(self,index):return self.base[int(self.ordinals[index])]


def _binary_span_paths(root:Path,split:str,family:str)->dict[str,Path]:
 family_tokens=root/f"{family}.bin"
 prefix=family if family_tokens.is_file() else f"{split}_{family}"
 stem=root/f"{prefix}.doc_spans"
 return {"start":Path(str(stem)+".start.npy"),
         "length":Path(str(stem)+".length.npy"),
         "cumulative":Path(str(stem)+".cumulative_starts.npy"),
         "metadata":Path(str(stem)+".metadata.npy"),
         "sha256":Path(str(stem)+".sha256.bin")}


def _sha256_file(path:Path)->str:
 digest=hashlib.sha256()
 with path.open("rb") as stream:
  for block in iter(lambda:stream.read(8<<20),b""):digest.update(block)
 return digest.hexdigest()


def _load_view_index(root:Path,split:str,family:str,base,view_path:Path):
 """Load and verify an immutable view emitted by document_corpus_view_v1."""
 view_path=Path(view_path)
 if view_path.is_symlink() or not view_path.is_file():
  raise ValueError("invalid document-view ordinal index")
 if not view_path.name.endswith("_doc_ordinals.npy"):
  raise ValueError("view index filename must end in _doc_ordinals.npy")
 cumulative_path=view_path.with_name(view_path.name[:-len("_doc_ordinals.npy")]+"_cumulative_starts.npy")
 receipt_path=view_path.with_name(view_path.name[:-len("_doc_ordinals.npy")] + "_receipt.json")
 for path in (cumulative_path,receipt_path):
  if path.is_symlink() or not path.is_file():raise ValueError("incomplete document-view artifact")
 try:
  ordinals=np.load(view_path,mmap_mode="r",allow_pickle=False)
  cumulative=np.load(cumulative_path,mmap_mode="r",allow_pickle=False)
  receipt=json.loads(receipt_path.read_text(encoding="utf8"))
 except Exception as exc:raise ValueError("could not load document-view artifact") from exc
 manifest_path=root/"build_manifest.json"
 if not manifest_path.is_file() or manifest_path.is_symlink():raise ValueError("missing corpus build manifest")
 manifest_sha=hashlib.sha256(manifest_path.read_bytes()).hexdigest()
 paths=_binary_span_paths(root,split,family)
 try:metadata=np.load(paths["metadata"],mmap_mode="r",allow_pickle=False)
 except Exception as exc:raise ValueError("view sampling requires a binary metadata index") from exc
 if (ordinals.ndim!=1 or ordinals.dtype!=np.dtype(np.int64) or len(ordinals)==0 or
     cumulative.ndim!=1 or cumulative.dtype!=np.dtype(np.int64) or cumulative.shape!=ordinals.shape or
     metadata.ndim!=1 or metadata.shape!=(len(base),) or
     metadata.dtype.names is None or "holdout_flag" not in metadata.dtype.names):
  raise ValueError("document-view index geometry is invalid")
 if (receipt.get("schema")!="t64-document-view-receipt-v1" or
     receipt.get("algorithm")!="splitmix64-pps-token-budget-v1" or
     receipt.get("split")!=split or receipt.get("family")!=family or
     receipt.get("root_manifest_sha256")!=manifest_sha or
     receipt.get("index_path")!=view_path.name or
     receipt.get("index_sha256")!=_sha256_file(view_path) or
     receipt.get("cumulative_starts_path")!=cumulative_path.name or
     receipt.get("cumulative_starts_sha256")!=_sha256_file(cumulative_path) or
     receipt.get("index_count")!=len(ordinals) or
     receipt.get("document_count")!=len(ordinals) or
     receipt.get("index_dtype")!="little-endian int64 global document ordinal" or
     len(receipt.get("spec_sha256", ""))!=64):
  raise ValueError("document-view receipt does not match root or index")
 last_ordinal=-1;running=0;tokens_total=0
 for first in range(0,len(ordinals),262144):
  end=min(len(ordinals),first+262144)
  rows=np.asarray(ordinals[first:end],dtype=np.int64)
  if (np.any(rows<0) or np.any(rows>=len(base)) or int(rows[0])<=last_ordinal or
      (len(rows)>1 and np.any(rows[1:]<=rows[:-1]))):
   raise ValueError("view ordinals are out of range or not strictly increasing")
  lengths=np.asarray(base.lengths[rows],dtype=np.int64)
  if np.any(lengths<2):raise ValueError("view contains a document with no trainable starts")
  flags=np.asarray(metadata["holdout_flag"][rows],dtype=np.uint8)
  if np.any(flags & np.uint8(0b10)):
   raise ValueError("view contains a mandatory locked-eval exclusion")
  if split=="train" and np.any(flags & np.uint8(0b01)):
   raise ValueError("train view contains a validation holdout document")
  if split=="val" and np.any((flags & np.uint8(0b01))==0):
   raise ValueError("validation view contains a non-validation document")
  if receipt.get("persona_marker")=="exclude" and np.any(flags & np.uint8(0b100)):
   raise ValueError("view contains a persona-marker document excluded by its receipt")
  expected=running+np.cumsum(lengths-1,dtype=np.int64)
  if not np.array_equal(cumulative[first:end],expected):
   raise ValueError("view cumulative starts disagree with selected document spans")
  running=int(expected[-1]);tokens_total+=int(np.sum(lengths,dtype=np.uint64))
  last_ordinal=int(rows[-1])
 if (running!=receipt.get("selected_sample_start_count") or
     tokens_total!=receipt.get("selected_token_count")):
  raise ValueError("view receipt counts disagree with selected spans")
 return SelectedBinarySpanIndex(base,ordinals),cumulative,running,len(ordinals)


def _validate_binary_spans(starts,lengths,token_count:int)->None:
 if starts.ndim!=1 or lengths.ndim!=1 or starts.shape!=lengths.shape or len(starts)==0:
  raise ValueError("binary document span index geometry is invalid")
 if starts.dtype!=np.dtype(np.int64) or lengths.dtype!=np.dtype(np.int64):
  raise ValueError("binary document span arrays must be int64")
 previous_end=0
 chunk_docs=262144
 for first in range(0,len(starts),chunk_docs):
  end=min(len(starts),first+chunk_docs)
  s=starts[first:end];n=lengths[first:end]
  if np.any(n<=0) or int(s[0])!=previous_end:
   raise ValueError("document boundaries corrupt or out of order")
  if len(s)>1:
   expected=previous_end+np.cumsum(n[:-1],dtype=np.int64)
   if not np.array_equal(s[1:],expected):
    raise ValueError("document boundaries corrupt or out of order")
  previous_end=int(s[-1])+int(n[-1])
 if previous_end!=token_count:
  raise ValueError("document index does not cover source data")


def _span_mask_counts(starts,lengths,mask,first:int,end:int)->np.ndarray:
 s=starts[first:end];n=lengths[first:end]
 lo=int(s[0]);hi=int(s[-1])+int(n[-1])
 raw=np.asarray(mask[lo:hi],dtype=np.uint8)
 # Count nonzero bytes, matching the historical JSON/mask validation.
 active=(raw!=0).astype(np.uint64)
 offsets=(s-lo).astype(np.int64,copy=False)
 return np.add.reduceat(active,offsets)


def _next_nonempty_json_row(stream):
 for line in stream:
  if line.strip():return json.loads(line)
 return None


def _load_binary_spans(root:Path,split:str,family:str,tokens,mask):
 """Load the optional binary index without materializing per-document rows."""
 paths=_binary_span_paths(root,split,family)
 present=[p.exists() or p.is_symlink() for p in paths.values()]
 if not any(present):return None
 if (not paths["start"].is_file() or paths["start"].is_symlink() or
     not paths["length"].is_file() or paths["length"].is_symlink()):
  raise ValueError("partial or invalid binary document span index")
 try:
  starts=np.load(paths["start"],mmap_mode="r",allow_pickle=False)
  lengths=np.load(paths["length"],mmap_mode="r",allow_pickle=False)
 except Exception as exc:
  raise ValueError("could not load binary document span index") from exc
 _validate_binary_spans(starts,lengths,len(tokens))
 if paths["sha256"].exists() or paths["sha256"].is_symlink():
  if (not paths["sha256"].is_file() or paths["sha256"].is_symlink() or
      paths["sha256"].stat().st_size!=len(starts)*32):
   raise ValueError("binary document SHA index geometry is invalid")
 n_docs=len(starts);chunk_docs=16384
 cumulative=None
 if paths["cumulative"].exists() or paths["cumulative"].is_symlink():
  if not paths["cumulative"].is_file() or paths["cumulative"].is_symlink():
   raise ValueError("invalid cumulative document start index")
  try:cumulative=np.load(paths["cumulative"],mmap_mode="r",allow_pickle=False)
  except Exception as exc:raise ValueError("could not load cumulative document start index") from exc
  if cumulative.ndim!=1 or cumulative.shape!=(n_docs,) or cumulative.dtype!=np.dtype(np.int64):
   raise ValueError("cumulative document start index geometry is invalid")
 else:
  if n_docs>1_000_000:
   raise ValueError("scaled binary index requires a memory-mapped cumulative_starts.npy")
  cumulative=np.empty(n_docs,dtype=np.int64)
 json_path=root/f"{split}_{family}.doc_spans.jsonl"
 have_json=json_path.exists() or json_path.is_symlink()
 if have_json and (not json_path.is_file() or json_path.is_symlink()):
  raise ValueError("invalid document-span JSON fallback")
 json_stream=json_path.open(encoding="utf8") if have_json else None
 total=0;valid_docs=0
 try:
  for first in range(0,n_docs,chunk_docs):
   end=min(n_docs,first+chunk_docs)
   s=starts[first:end];n=lengths[first:end]
   if mask is None:
    counts=None;sample_counts=np.maximum(n-1,0)
   else:
    counts=_span_mask_counts(starts,lengths,mask,first,end)
    sample_counts=np.where((counts>0)&(n>=2),n-1,0)
   expected=total+np.cumsum(sample_counts,dtype=np.int64)
   if json_stream is not None:
    for offset in range(end-first):
     row=_next_nonempty_json_row(json_stream)
     if row is None:raise ValueError("document JSON does not cover binary span index")
     lo=int(s[offset]);hi=lo+int(n[offset])
     if int(row["start"])!=lo or int(row["end"])!=hi:
      raise ValueError("document JSON disagrees with binary span index")
     if (mask is not None and "assistant_target_tokens" in row and
         int(row["assistant_target_tokens"])!=int(counts[offset])):
      raise ValueError("source assistant mask count mismatches spans")
   if paths["cumulative"].exists():
    if not np.array_equal(cumulative[first:end],expected):
     raise ValueError("cumulative document start index disagrees with spans/mask")
   else:
    cumulative[first:end]=expected
   valid_docs+=int(np.count_nonzero(sample_counts))
   total=int(expected[-1])
  if json_stream is not None and _next_nonempty_json_row(json_stream) is not None:
   raise ValueError("document JSON has rows beyond binary span index")
 finally:
  if json_stream is not None:json_stream.close()
 if total<=0:raise ValueError("no trainable document spans: "+family)
 return BinarySpanIndex(starts,lengths),cumulative,total,valid_docs


def _manifest_pretrain_only(root:Path)->bool:
 manifest=root/"build_manifest.json"
 if not manifest.is_file() or manifest.is_symlink():return False
 try:data=json.loads(manifest.read_text(encoding="utf8"))
 except Exception as exc:raise ValueError("invalid corpus build manifest") from exc
 return isinstance(data,dict) and data.get("pretrain_only") is True


class DocumentMaskedSamplerV2:
 def __init__(self,root:Path,split:str,seq_len:int,mix:dict[str,float],
              eos_token_id:int=0,vocab_size:int=8192,seed:int=1996,
              family_roots:dict[str,Path]|None=None,left_ctx_len:int=2,
              view_indices:dict[str,Path]|None=None):
  # family_roots: optional {family: separate compiled root} so extra families (e.g. knowledge_v1
  # simplewiki/facts) can be mixed with the main root. Default None keeps single-root behaviour.
  if split not in ("train","val") or seq_len<8 or seq_len>4096:
   raise ValueError("invalid split or sequence length")
  if isinstance(left_ctx_len,bool) or not isinstance(left_ctx_len,int) or not 1<=left_ctx_len<=16:
   raise ValueError("invalid left_ctx_len")
  if root.is_symlink() or not root.is_dir():raise ValueError("invalid corpus root")
  self.eos=eos_token_id;self.vocab=vocab_size;self.seq_len=seq_len;self.left_ctx_len=left_ctx_len
  self.rng=np.random.default_rng(seed)
  self.last_batch_metadata=[]
  self.tokens={};self.mask={};self.docs={}
  self.cumulative_starts={};self.total_starts={}
  self.binary_index={};self.trainable_docs={};self.excluded_start_offsets={}
  self.names=[]
  self.family_roots=dict(family_roots or {})
  self.view_indices={name:Path(path) for name,path in (view_indices or {}).items()}
  if set(self.view_indices)-set(mix):raise ValueError("view index names must be enabled sampler families")
  for family,share in mix.items():
   if share<=0:continue
   froot=self.family_roots.get(family,root)
   if froot.is_symlink() or not froot.is_dir():raise ValueError("invalid corpus root")
   shared_superset=froot/f"{family}.bin"
   if shared_superset.is_file():
    if family not in self.view_indices:
     raise ValueError("shared superset family requires a split-filtered view index: "+family)
    b=shared_superset
    mask=froot/f"{family}.assistant_mask.bin"
    spans=froot/f"{family}.doc_spans.jsonl"
   else:
    b=froot/f"{split}_{family}.bin"
    mask=froot/f"{split}_{family}.assistant_mask.bin"
    spans=froot/f"{split}_{family}.doc_spans.jsonl"
   if not b.is_file() or b.is_symlink() or b.stat().st_size%2:
    raise ValueError("invalid token file: "+family)
   a=np.memmap(b,dtype=np.uint16,mode="r")
   if mask.is_file() and not mask.is_symlink():
    if b.stat().st_size!=mask.stat().st_size*2:
     raise ValueError("token/mask/span bytes mismatch: "+family)
    m=np.memmap(mask,dtype=np.uint8,mode="r")
   elif mask.exists() or mask.is_symlink():
    raise ValueError("invalid assistant mask: "+family)
   elif _manifest_pretrain_only(froot):
    m=None
   else:
    raise ValueError("missing assistant mask without pretrain_only manifest: "+family)
   indexed=_load_binary_spans(froot,split,family,a,m)
   if indexed is not None:
    docs,cumulative,total,valid_docs=indexed
    if family in self.view_indices:
     if m is not None:raise ValueError("view sampler requires the mask-free pretrain-only root")
     docs,cumulative,total,valid_docs=_load_view_index(
         froot,split,family,docs,self.view_indices[family])
    self.tokens[family]=a;self.mask[family]=m;self.docs[family]=docs
    self.binary_index[family]=True;self.cumulative_starts[family]=cumulative
    self.total_starts[family]=total;self.trainable_docs[family]=valid_docs
    self.excluded_start_offsets[family]=(np.empty(0,dtype=np.int64),np.empty(0,dtype=np.int64))
    self.names.append(family)
    continue
   if not spans.is_file() or spans.is_symlink():
    raise ValueError("missing document-span index: "+family)
   entries=[json.loads(row) for row in spans.read_text().splitlines() if row]
   valid=[]
   last=0
   for j in entries:
    a0,a1=int(j["start"]),int(j["end"])
    if a0!=last or not a0<a1<=len(a):
     raise ValueError("document boundaries corrupt or out of order")
    if m is not None and j["assistant_target_tokens"]!=int(np.count_nonzero(m[a0:a1])):
     raise ValueError("source assistant mask count mismatches spans")
    if a1-a0>=2 and (m is None or j.get("assistant_target_tokens",0)>0):
     valid.append((a0,a1))
    last=a1
   if last!=len(a):
    raise ValueError("document index does not cover source data")
   if not valid:
    raise ValueError("no trainable document spans: "+family)
   self.tokens[family]=a;self.mask[family]=m;self.docs[family]=valid
   self.binary_index[family]=False;self.trainable_docs[family]=len(valid)
   self.excluded_start_offsets[family]=(np.empty(0,dtype=np.int64),np.empty(0,dtype=np.int64))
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
  batch_metadata=[]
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
    if self.binary_index[family]:
     allowed_before,removed_prefix=self.excluded_start_offsets[family]
     skipped=int(np.searchsorted(allowed_before,draw,side="right"))
     if skipped:draw+=int(removed_prefix[skipped-1])
    index=int(np.searchsorted(self.cumulative_starts[family],draw,side="right"))
    lo,hi=spans[index]
    previous=int(self.cumulative_starts[family][index-1]) if index else 0
    start=lo+(draw-previous)
    stop=min(hi,start+L)
    positions=np.asarray(data[start:stop],dtype=np.int64)
    if len(positions)<2:continue
    if m is not None:
     label_mask=np.asarray(m[start+1:stop],dtype=bool)
     if not np.any(label_mask):continue
    tokens[ix,:len(positions)]=positions
    avail=min(self.left_ctx_len,start-lo)
    if avail>0:left[ix,self.left_ctx_len-avail:]=data[start-avail:start].astype(np.int64)
    # Left-padded by vocab_size sentinel so Engram never crosses documents.
    raw=np.asarray(data[start+1:stop],dtype=np.int64)
    if m is None:
     targets[ix,:len(raw)]=raw
     valid_count+=len(raw)
    else:
     targets[ix,:len(raw)]=np.where(label_mask,raw,-100)
     valid_count+=int(np.sum(label_mask))
    batch_metadata.append({"family":family,"document_start":int(lo),
                           "token_start":int(start),"token_stop":int(stop)})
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
  self.last_batch_metadata=batch_metadata
  return T[:,:-1],Y,C,valid_count

 def batch_with_metadata(self,batch_size:int,device:torch.device,rank:int=0,world_size:int=1):
  """Explicit debug/evaluation hook; normal batch() returns its historical four values."""
  x,y,left,count=self.batch(batch_size,device,rank=rank,world_size=world_size)
  return x,y,left,count,list(self.last_batch_metadata)

def masked_next_token_nll(logits:torch.Tensor,y:torch.Tensor)->torch.Tensor:
 if logits.shape[:2]!=y.shape or y.dtype!=torch.long:
  raise ValueError("logit/label geometry mismatch")
 if not torch.any(y!=-100):
  raise ValueError("no assistant/LM targets in batch")
 return torch.nn.functional.cross_entropy(
   logits.float().reshape(-1,logits.shape[-1]),y.reshape(-1),ignore_index=-100)
