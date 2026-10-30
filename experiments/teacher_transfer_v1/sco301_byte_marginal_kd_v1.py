#!/usr/bin/env python3
"""Cross-vocabulary next-*byte* marginal KD mapping for LFM/Tensor64.

This is NOT ICLR 2026's exact next-target-token subset-BPE algorithm.
At one common, canonical decoded prefix, teacher/student next-token logits
can each be aggregated by the FIRST ByteLevel byte of their output token,
plus native special-token identities and explicit unmapped-vocabulary mass.
This is a mathematically matched first-emitted-byte event, NOT a full
next-token/next-string distribution; it is a possible auxiliary KD loss.
No model loading, GPU, weights, training or protected evaluation access.
"""
from __future__ import annotations
import argparse, hashlib, json, math
from pathlib import Path
from typing import Any

SOURCE_SHA="c4687c0046da6579aba6f9aa713e9bed61e5fd210b0e012028ae57751d028689"
TARGET_SHA="893dc5871adad81eb4b9526b652e7b4b24043a2e95a47e72cfdbddafee0cf356"
SOURCE_MODEL_OUTPUT=128_000
TARGET_MODEL_OUTPUT=16_384
PROVENANCE="sco301-byte-first-marginal-KD-v1"

def sha(path:Path)->str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for part in iter(lambda:f.read(1<<20),b""):h.update(part)
    return h.hexdigest()

def bytelevel_decoder()->dict[str,int]:
    # HF ByteLevel / GPT-2 bytes_to_unicode bijection (256 raw bytes).
    bs=list(range(ord("!"),ord("~")+1))+list(range(ord("¡"),ord("¬")+1))+list(range(ord("®"),ord("ÿ")+1))
    cs=bs[:]
    n=0
    for b in range(256):
        if b not in bs:
            bs.append(b);cs.append(256+n);n+=1
    mapping={chr(c):b for b,c in zip(bs,cs)}
    if len(mapping)!=256 or set(mapping.values())!=set(range(256)):
        raise AssertionError("ByteLevel mapping is not bijective")
    return mapping

def event_labels(source:dict[str,Any],target:dict[str,Any])->list[str]:
    s={x["content"] for x in source["added_tokens"]}
    t={x["content"] for x in target["added_tokens"]}
    if s!=t or len(s)!=124:
        raise ValueError("native source/target special vocabularies differ")
    return [f"byte:{x:02x}" for x in range(256)]+[
        "special:"+value for value in sorted(s)]+["unmapped"]

def map_ids(document:dict[str,Any],output_width:int,labels:list[str])->dict[str,Any]:
    if document["model"]["type"]!="BPE":
        raise ValueError("BPE tokenizer required")
    core=document["model"]["vocab"]
    added={int(x["id"]):x["content"] for x in document["added_tokens"]}
    labelids={name:i for i,name in enumerate(labels)}
    byte_decoder=bytelevel_decoder()
    indexes=[len(labels)-1]*output_width
    seen=set()
    for piece,tid in core.items():
        if type(tid)!=int or not 0<=tid<output_width or tid in seen:
            raise ValueError("invalid duplicated/out-of-range model token ID")
        seen.add(tid)
        if tid in added:
            continue # special overrides raw piece spellings
        if not piece or piece[0] not in byte_decoder:
            raise ValueError(f"non-ByteLevel first glyph for model token ID {tid}")
        indexes[tid]=byte_decoder[piece[0]]
    for tid,content in added.items():
        if tid>=output_width or tid<0 or indexes[tid]!=len(labels)-1 and tid not in seen:
            raise ValueError("invalid AddedToken ID")
        indexes[tid]=labelids["special:"+content]
    native_count=sum(i>=256 and i<len(labels)-1 for i in indexes)
    if native_count!=124:
        raise ValueError("not exactly 124 native AddedToken event IDs")
    num_orphan=sum(i==len(labels)-1 for i in indexes)
    # Can report unmapped mass; do not redistribute it onto valid text bytes.
    counts={name:indexes.count(i) for i,name in enumerate(labels)}
    return {"output_width":output_width,"event_index_per_token":indexes,
        "unmapped_output_ids":num_orphan,
        "native_added_token_ids":native_count,
        "byte_tokens":sum(counts[x] for x in labels[:256]),
        "event_counts":counts}

def group_next_token_probabilities(logits:list[float],index:list[int],num_events:int)->list[float]:
    if len(logits)!=len(index) or not logits or num_events<=1:
        raise ValueError("shape mismatch")
    if any(not math.isfinite(x) for x in logits) or any(not 0<=i<num_events for i in index):
        raise ValueError("nonfinite logit or invalid event ID")
    zmax=max(logits)
    numer=[0.0]*num_events
    for value,event in zip(logits,index):
        numer[event]+=math.exp(value-zmax)
    denom=math.fsum(numer)
    if denom<=0 or not math.isfinite(denom):
        raise ValueError("invalid probability normalizer")
    return [v/denom for v in numer]

def first_byte_kl(teacher:list[float],student:list[float],orphan_id:int,
                  *,max_orphan_mass:float=0.005)->dict[str,float|str]:
    """KL on valid mapped events, conditional on decodable teacher/student tokens.

    Reject high unmapped teacher or student probability instead of silently
    renormalizing invalid IDs or treating byte buckets as complete tokens.
    """
    if len(teacher)!=len(student) or len(teacher)!=orphan_id+1:
        raise ValueError("nonmatching marginal event vocabularies")
    if any(not math.isfinite(x) or x<0 for x in teacher+student):
        raise ValueError("invalid marginal probability")
    if max(abs(sum(teacher)-1),abs(sum(student)-1))>1e-5:
        raise ValueError("unnormalized event probability")
    if teacher[orphan_id]>max_orphan_mass or student[orphan_id]>max_orphan_mass:
        raise ValueError("unmapped output probability exceeds admissible limit")
    ta=1-teacher[orphan_id];sa=1-student[orphan_id]
    kl=0.0
    for t,s in zip(teacher[:orphan_id],student[:orphan_id]):
        if t:
            if s<=0:raise ValueError("student zero probability for positive teacher event")
            kl+=(t/ta)*math.log((t/ta)/(s/sa))
    return {"kl_nats":max(0.0,kl),"teacher_unmapped_mass":teacher[orphan_id],
            "student_unmapped_mass":student[orphan_id],
            "normalization":"condition_on_output_token_decodable",
            "claim":"conditional next-byte/native-special EVENT KL only"}

def torch_student_first_byte_kl(teacher_event_probs:Any,student_logits:Any,
                                student_group_ids:Any,*,max_orphan_mass:float=0.005)->Any:
    """Differentiable auxiliary KD for batches of *paired canonical text prefixes*.

    teacher_event_probs: [B,381] or [B,T,381] already grouped using ORIGINAL
      teacher logits, including unmapped mass. Do not project top32 only.
    student_logits: [B,16K] or [B,T,16K], same visible UTF-8 prefix.
    student_group_ids: [16K] long, from the pinned student tokenizer mapping.
    The losses are conditional on decodable next-token events. Skip high orphan
    source mass instead of manufacturing probability under missing teacher IDs.
    """
    import torch
    if teacher_event_probs.shape[:-1]!=student_logits.shape[:-1]:
        raise ValueError("batch/sequence dimensions differ")
    if teacher_event_probs.shape[-1]!=381 or student_group_ids.shape!=(student_logits.shape[-1],):
        raise ValueError("381-event/target vocabulary shape mismatch")
    if not torch.is_floating_point(teacher_event_probs) or not torch.is_floating_point(student_logits):
        raise ValueError("logits and probs must be floating tensors")
    if student_group_ids.dtype!=torch.long or student_group_ids.device!=student_logits.device:
        raise ValueError("student event map must be long on student logits device")
    if not torch.all(torch.isfinite(teacher_event_probs)):
        raise ValueError("nonfinite teacher events")
    t=teacher_event_probs.float()
    if bool((t<0).any()) or bool(((t.sum(-1)-1).abs()>1e-4).any()):
        raise ValueError("teacher event mass not normalized")
    if bool((t[...,-1]>max_orphan_mass).any()):
        raise ValueError("teacher unmapped mass too large; skip the prefix")
    p=torch.softmax(student_logits.float(),dim=-1)
    grouped=torch.zeros(*p.shape[:-1],381,device=p.device,dtype=p.dtype)
    ids=student_group_ids.expand_as(p)
    grouped.scatter_add_(-1,ids,p)
    if bool((grouped[...,-1]>max_orphan_mass).any()):
        raise ValueError("student unmapped mass too large")
    ta=t[...,:-1]/(1.0-t[...,-1:])
    sa=grouped[...,:-1]/(1.0-grouped[...,-1:])
    loss=(ta*torch.where(ta>0,(ta.clamp_min(1e-25).log()-sa.clamp_min(1e-25).log()),0.)).sum(-1)
    return loss.mean()

def build(source:Path,target:Path)->dict[str,Any]:
    if sha(source)!=SOURCE_SHA or sha(target)!=TARGET_SHA:
        raise ValueError("tokenizer source SHA differs")
    s=json.loads(source.read_text(encoding="utf-8"))
    t=json.loads(target.read_text(encoding="utf-8"))
    labels=event_labels(s,t)
    first=map_ids(s,SOURCE_MODEL_OUTPUT,labels)
    second=map_ids(t,TARGET_MODEL_OUTPUT,labels)
    if second["unmapped_output_ids"] or second["output_width"]!=TARGET_MODEL_OUTPUT:
        raise ValueError("target output vocabulary is not closed")
    if first["native_added_token_ids"]!=second["native_added_token_ids"]:
        raise ValueError("AddedToken identity mismatch")
    return {"schema":PROVENANCE,"evidence":"HOST_CPU_TOPOLOGY_UNCLEAN",
      "source_sha256":SOURCE_SHA,"target_sha256":TARGET_SHA,
      "source_model_output_size":SOURCE_MODEL_OUTPUT,
      "student_model_output_size":TARGET_MODEL_OUTPUT,
      "event_order":labels,
      "source":first,"target":second,
      "first_byte_event_count":256,"special_event_count":124,
      "unmapped_event_id":len(labels)-1,
      "requires_both_models_conditioned_on_same_visible_text":True,
      "requires_shared_complete_byte_prefix":True,
      "requires_native_special_roles_to_match_by_spellings_not_ids":True,
      "source_unmapped_outputs_reported_not_dropped":True,
      "scope":"first emitted ByteLevel byte or exact native special; NOT full token KD",
      "notes":[
         "Use only after a fixed-prompt source and target canonical boundary check.",
         "Empty/unmapped output ID mass is explicit; skip examples if too large.",
         "Native special token categories use spelling, not relocated IDs.",
         "Do not assume any arbitrary source next-token is canonical under BPE.",
         "The method provides a differentiable group loss on student logits with scatter_add; no training implemented here.",
         "Teacher full source-output logits are required; top32 alone loses most grouped byte mass.",
         "This approach does not heal the 8B teacher or change the student's trained tokenizer.",
         "No gradient code/fit or actual model probabilities measured in this audit.",
      ]}
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--target",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    if a.output.exists() or a.output.is_symlink():raise FileExistsError("create-only byte grouping")
    artifact=build(a.source,a.target)
    with a.output.open("x",encoding="utf-8") as f:json.dump(artifact,f,ensure_ascii=False,separators=(",",":"))
    print(json.dumps({"output":str(a.output),"sha256":sha(a.output),
        "source_output_width":SOURCE_MODEL_OUTPUT,
        "target_output_width":TARGET_MODEL_OUTPUT,
        "event_classes":len(artifact["event_order"]),
        "source_unmapped_ids":artifact["source"]["unmapped_output_ids"],
        "student_unmapped_ids":artifact["target"]["unmapped_output_ids"],
        "source_byte_tokens":artifact["source"]["byte_tokens"],
        "student_byte_tokens":artifact["target"]["byte_tokens"],
        "no_model_or_gpu_run":True},indent=2))
if __name__=="__main__":main()
