#!/usr/bin/env python3
"""SCO-301: source-125K -> target-16K full-vocab byte-prefix soft targets.

BPM (Wang et al., arXiv 2607.22334): assign each teacher token to the LONGEST
student token whose ByteLevel bytes prefix the teacher token's bytes. Native
added tokens map by exact spelling, and unrecognized output IDs go to an
explicit residual bucket. This is a first-hop *approximation* on n:1 spans:
we do NOT implement teacher multi-token chain completion or claim the paper's
>99% exact-position rate on Tensor64. No model change or GPU use.
"""
from __future__ import annotations
import argparse,hashlib,json,math
from pathlib import Path
from typing import Any
try:
    from . import sco301_byte_marginal_kd_v1 as byte
except ImportError:
    import sco301_byte_marginal_kd_v1 as byte

SOURCE_WIDTH=128_000
STUDENT_WIDTH=16_384
RESIDUAL=STUDENT_WIDTH
SOURCE_SHA=byte.SOURCE_SHA
TARGET_SHA=byte.TARGET_SHA
PAPER="https://arxiv.org/abs/2607.22334"

def sha(p:Path)->str:return byte.sha(p)
def make_trie(target:dict[str,Any],bytemap:dict[str,int]):
    trie={}
    specials={int(x["id"]) for x in target["added_tokens"]}
    count=0
    for piece,tid in target["model"]["vocab"].items():
        if tid in specials:continue
        if not isinstance(piece,str) or not piece:raise ValueError("empty student piece")
        try:payload=bytes(bytemap[x] for x in piece)
        except KeyError as e:raise ValueError("non-ByteLevel glyph") from e
        node=trie
        for v in payload:node=node.setdefault(v,{})
        if None in node:raise ValueError("two student tokens have identical decoded bytes")
        node[None]=tid;count+=1
    return trie,count

def longest_prefix(trie:dict[int|None,Any],payload:bytes)->tuple[int|None,int]:
    node=trie;best_id=None;best_length=0
    for n,val in enumerate(payload,1):
        if val not in node:break
        node=node[val]
        if None in node:best_id=node[None];best_length=n
    return best_id,best_length

def build_map(source:dict[str,Any],target:dict[str,Any],
              source_width:int=SOURCE_WIDTH,student_width:int=STUDENT_WIDTH)->dict[str,Any]:
    s=source["model"];t=target["model"]
    if s.get("type")!="BPE" or t.get("type")!="BPE":
        raise ValueError("only ByteLevel BPE vocabularies")
    s_added={int(x["id"]):x["content"] for x in source["added_tokens"]}
    t_added={x["content"]:int(x["id"]) for x in target["added_tokens"]}
    if set(s_added.values())!=set(t_added) or len(t_added)!=124:
        raise ValueError("native AddedToken set changed")
    for i,entry in enumerate(target["added_tokens"]):
        if entry["content"] not in t_added or not 0<=entry["id"]<student_width:
            raise ValueError("invalid student AddedToken")
    decoder=byte.bytelevel_decoder()
    trie,ntrie=make_trie(target,decoder)
    ids=[student_width]*source_width
    counts={"exact_same_bytes":0,"source_longer_than_prefix":0,
            "native_special":0,"unmatched_bytes":0,"orphan_output_ids":0,
            "mapped_byte_length":0,"source_byte_length":0}
    seen=set()
    s_bytes={}
    t_bytes={}
    # Explicit student lookup lets us prove the prefix never changes the first
    # emitted byte, while not making claims about canonical multi-token paths.
    for piece,tid in t["vocab"].items():
        if tid in set(t_added.values()):continue
        t_bytes[tid]=bytes(decoder[ch] for ch in piece)
    for piece,tid in s["vocab"].items():
        if type(tid)!=int or not 0<=tid<source_width or tid in seen:
            raise ValueError("duplicate/out-of-range original token")
        seen.add(tid)
        if tid in s_added:continue
        raw=bytes(decoder[ch] for ch in piece)
        selected,match=longest_prefix(trie,raw)
        if selected is None:
            counts["unmatched_bytes"]+=1
        else:
            if t_bytes[selected]!=raw[:match] or match<=0:
                raise AssertionError("nonprefix projection")
            ids[tid]=selected
            counts["mapped_byte_length"]+=match
            counts["source_byte_length"]+=len(raw)
            if match==len(raw):counts["exact_same_bytes"]+=1
            else:counts["source_longer_than_prefix"]+=1
            s_bytes[tid]=raw
    for sid,text in s_added.items():
        if not 0<=sid<source_width or text not in t_added:
            raise ValueError("special output ID invalid")
        ids[sid]=t_added[text]
        counts["native_special"]+=1
    counts["orphan_output_ids"]=ids.count(student_width)
    if counts["native_special"]!=124 or counts["orphan_output_ids"]<0:
        raise ValueError("native special count or output orphan error")
    if (counts["exact_same_bytes"]+counts["source_longer_than_prefix"]+
        counts["native_special"]+counts["orphan_output_ids"]!=source_width):
        raise ValueError("all source model output IDs must be accounted exactly once")
    # Cross-check the first byte/special event aggregation against the
    # independent, previously implemented byte-marginal mapper.
    label=byte.event_labels(source,target)
    old_first=byte.map_ids(source,source_width,label)["event_index_per_token"]
    new_first=byte.map_ids(target,student_width,label)["event_index_per_token"]
    wrong=[]
    for sid,dest in enumerate(ids):
        expected_event=new_first[dest] if dest!=student_width else len(label)-1
        if old_first[sid]!=expected_event:
            wrong.append(sid)
    if wrong:
        raise ValueError(f"prefix projection changes first-byte event for {len(wrong)} IDs; example={wrong[:3]}")
    return {
        "schema":"sco301-byte-prefix-marginal-BPM-first-hop-v1",
        "evidence":"HOST_CPU_STATIC_TOKENIZER_MAP_NOT_MODEL_KD",
        "source_output_width":source_width,
        "student_output_width":student_width,
        "student_residual_id":RESIDUAL,
        "source_to_student_or_residual":ids,
        "mapping_counts":counts,
        "target_non_special_trie_entries":ntrie,
        "all_non_residual_mappings_preserve_first_byte_or_native_special":True,
        "paper":PAPER,
        "warning":"One teacher token mapped to a student prefix; does NOT implement multi-teacher-token n:1 chaining or establish accuracy as in the paper.",
        "marginal_requires_compatible_conditioned_visible_prefix":True,
        "requires_full_teacher_logits_including_tail_mass":True,
        "source_orphan_mass_must_be_measured_before_KL":True,
        "no_gpu_or_model_run":True,
    }

def pytorch_bpm_kl(teacher_logits:Any,student_logits:Any,teacher_to_student_map:Any,
                   *,max_residual_mass:float=.005)->Any:
    """Differentiable student KL under dense first-hop BPM teacher target.

    Teacher probabilities are projected with scatter_add into the 16384 valid
    student IDs and explicit residual; model output rows that are absent in
    the source tokenizer cannot be discarded before computing the normalization.
    """
    import torch
    if teacher_logits.shape[:-1]!=student_logits.shape[:-1] or teacher_logits.shape[-1]!=SOURCE_WIDTH or student_logits.shape[-1]!=STUDENT_WIDTH:
        raise ValueError("full teacher/student logits shapes required")
    if teacher_to_student_map.shape!=(SOURCE_WIDTH,) or teacher_to_student_map.dtype!=torch.long:
        raise ValueError("full integer 128K map is required")
    if teacher_to_student_map.device!=teacher_logits.device or teacher_logits.device!=student_logits.device:
        raise ValueError("all tensors must share one compute device")
    if bool((teacher_to_student_map<0).any()) or bool((teacher_to_student_map>RESIDUAL).any()):
        raise ValueError("invalid mapped target IDs")
    probs=torch.softmax(teacher_logits.float(),dim=-1)
    target=torch.zeros((*probs.shape[:-1],STUDENT_WIDTH+1),dtype=probs.dtype,device=probs.device)
    target.scatter_add_(-1,teacher_to_student_map.expand_as(probs),probs)
    if bool((target[...,-1]>max_residual_mass).any()):
        raise ValueError("source output residual too large: skip prefix, not silent renormalization")
    conditional=target[...,:-1]/(1-target[...,-1:])
    # Cross entropy term is differentiable only through the student.
    logq=torch.log_softmax(student_logits.float(),dim=-1)
    return (conditional*torch.where(conditional>0,
              conditional.clamp_min(1e-35).log()-logq,0)).sum(-1).mean()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("source","target","output"):p.add_argument("--"+arg,type=Path,required=True)
    a=p.parse_args()
    if a.output.exists() or a.output.is_symlink():raise FileExistsError("create-only output")
    if sha(a.source)!=SOURCE_SHA or sha(a.target)!=TARGET_SHA:
        raise ValueError("tokenizer SHA pin violated")
    original=json.loads(a.source.read_text(encoding="utf-8"))
    reduced=json.loads(a.target.read_text(encoding="utf-8"))
    result=build_map(original,reduced)
    result["source_sha256"]=sha(a.source)
    result["student_sha256"]=sha(a.target)
    with a.output.open("x",encoding="utf-8") as f:json.dump(result,f,ensure_ascii=False,separators=(",",":"))
    print(json.dumps({"out":str(a.output),"sha256":sha(a.output),"counts":result["mapping_counts"],
                      "all_first_byte_events_preserved":True,"no_gpu":True},indent=2))
if __name__=="__main__":main()
