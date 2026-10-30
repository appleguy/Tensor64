#!/usr/bin/env python3
"""Full-logit source teacher projection fidelity for SCO-301 native Ultra16K.

Consumes ALL teacher output logits: 248320 Qwen3.8-27B or 128000 LFM.
No model loading, no GPU, no generated text, no Stage A/B/lockbox.
Grouped probability mass is preserved INCLUDING 16K residual category.

Evaluates (1) actual unmapped teacher probability, (2) entropy,
(3) top-K AFTER projecting all teacher mass, and (4) damage incurred by
projecting only original teacher top-K. A pre-projection top32 cache is NOT
a valid replacement for full source logits.

Inputs must come from a separately authorized native trainer/scorer with
pinned source and event receipts. Synthetic fixtures are labeled as such.
"""
from __future__ import annotations
import argparse,array,hashlib,json,math,struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any,Iterable,Sequence

STUDENT_WIDTH=16_384
RESIDUAL_ID=16_384
SOURCE_WIDTHS={128_000,248_320}

def sha(path:Path)->str:
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(4*1024*1024),b""):h.update(block)
    return h.hexdigest()

def probs_from_logits(logits:Sequence[float])->list[float]:
    if not logits:raise ValueError("empty logits")
    if any(math.isnan(x) or x==math.inf for x in logits):
        raise ValueError("logits contain NaN or positive infinity")
    best=max(logits)
    if best==-math.inf:raise ValueError("all teacher logits are -infinity")
    numer=[math.exp(float(x)-best) if x!=-math.inf else 0.0 for x in logits]
    norm=math.fsum(numer)
    if not math.isfinite(norm) or norm<=0:raise ValueError("unstable softmax normalizer")
    return [x/norm for x in numer]

def stable_top_indices(probs:Sequence[float],k:int)->list[int]:
    if not 0<k<=len(probs):raise ValueError("invalid K")
    return sorted(range(len(probs)),key=lambda i:(-probs[i],i))[:k]

def entropy_nats(probs:Sequence[float])->float:
    return -math.fsum(x*math.log(x) for x in probs if x>0)

def project_full_teacher_logits(logits:Sequence[float],map_ids:Sequence[int],
                                *,ks:tuple[int,...]=(32,64,128))->dict[str,Any]:
    if len(logits) not in SOURCE_WIDTHS or len(map_ids)!=len(logits):
        raise ValueError("source model/output count or mapping length mismatch")
    if any(type(i)is not int or not 0<=i<=RESIDUAL_ID for i in map_ids):
        raise ValueError("bad source→student mapping")
    if 1 in map_ids:raise ValueError("PAD must receive no teacher mass")
    source_probs=probs_from_logits(logits)
    grouped=[0.0]*(STUDENT_WIDTH+1)
    for p,tid in zip(source_probs,map_ids):grouped[tid]+=p
    mass=math.fsum(grouped)
    if abs(mass-1.0)>1e-6:raise ValueError("probability mass not conserved")
    if grouped[1]!=0:raise AssertionError("student PAD got teacher probability")
    normalizer=1.0-grouped[RESIDUAL_ID]
    if not 0<normalizer<=1:raise ValueError("all source output mass unmapped")
    out={"source_output_width":len(logits),"target_width":STUDENT_WIDTH,
         "source_entropy_nats":entropy_nats(source_probs),
         "projected_entropy_including_residual_nats":entropy_nats(grouped),
         "source_unmapped_residual_mass":grouped[RESIDUAL_ID],
         "source_mapped_mass":normalizer,
         "mapped_student_EOS_mass":grouped[0],
         "mapped_student_PAD_mass":grouped[1],
         "source_max_logit":max(logits),
         "source_probs_sum":math.fsum(source_probs),
         "projected_probs_sum":mass,
         "source_nonzero_prob_ids":sum(x>0 for x in source_probs),
         "projected_nonzero_prob_ids":sum(x>0 for x in grouped),
         "projected_topK":{}, "source_topK_then_project":{}}
    for k in ks:
        if not 0<k<=STUDENT_WIDTH or k>len(logits):raise ValueError("invalid K")
        ordinary=stable_top_indices(grouped[:-1],k)
        top_ordinary=math.fsum(grouped[i] for i in ordinary)
        out["projected_topK"][str(k)]={
             "unconditional_ordinary_mass":top_ordinary,
             "ordinary_mass_conditional_on_mapped":top_ordinary/normalizer,
             "unconditional_tail_plus_residual":1.0-top_ordinary,
             "top_ids":ordinary}
        source_top=stable_top_indices(source_probs,k)
        sparse=[0.0]*(STUDENT_WIDTH+1)
        for j in source_top:sparse[map_ids[j]]+=source_probs[j]
        source_retained=math.fsum(source_probs[j] for j in source_top)
        full_l1=math.fsum(abs(a-b) for a,b in zip(grouped,sparse))
        if abs(full_l1-(1-source_retained))>3e-6:
            raise AssertionError("topK omitted teacher tail mass accounting failed")
        out["source_topK_then_project"][str(k)]={
            "original_teacher_topK_retained_mass":source_retained,
            "missing_source_tail_mass":1-source_retained,
            "L1_error_against_full_projection_unnormalized":full_l1,
            "sparse_projected_nonzero_ids":sum(x>0 for x in sparse),
            "sparse_residual_mass":sparse[RESIDUAL_ID]}
    return out

def read_full_float_logits(path:Path,expected_width:int)->list[float]:
    if path.is_symlink() or not path.is_file():raise ValueError("logits file absent/unsafe")
    if expected_width not in SOURCE_WIDTHS or path.stat().st_size!=4*expected_width:
        raise ValueError("raw logits file has the wrong source output width")
    result=array.array("f")
    with path.open("rb") as f:result.fromfile(f,expected_width)
    # Data is little endian; abort on a big-endian host to avoid false confidence.
    import sys
    if sys.byteorder!="little":raise ValueError("only little endian raw logits")
    return list(result)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("mapping","logits","output"):
        p.add_argument("--"+k,type=Path,required=True)
    p.add_argument("--mapping-sha256",required=True)
    p.add_argument("--logits-sha256",required=True)
    p.add_argument("--role",choices=("train","synthetic"),required=True)
    p.add_argument("--source-model",required=True)
    p.add_argument("--source-revision",required=True)
    p.add_argument("--prefix-sha256",required=True)
    a=p.parse_args()
    if a.output.exists() or a.output.is_symlink():raise FileExistsError("report is create-only")
    if sha(a.mapping)!=a.mapping_sha256:raise ValueError("teacher/Ultra map digest changed")
    raw=json.loads(a.mapping.read_text(encoding="utf-8"))
    mapping=raw.get("source_to_student_or_residual")
    if not isinstance(mapping,list):raise ValueError("no complete source projection map")
    width=len(mapping)
    if width not in SOURCE_WIDTHS:raise ValueError("unknown full source model output width")
    if sha(a.logits)!=a.logits_sha256:raise ValueError("teacher logit bytes digest differs")
    rows=read_full_float_logits(a.logits,width)
    score=project_full_teacher_logits(rows,mapping)
    # Protect raw prompt text; the scored prefix is referenced only by digest.
    result={"schema":"sco301-source-logit-to-ultra-fidelity-v1",
         "evidence":"HOST_REAL_MODEL_LOGITS" if a.role=="train" else "HOST_SYNTHETIC_LOGITS",
         "source_model":a.source_model,"source_revision":a.source_revision,
         "input_role":a.role,"prefix_sha256":a.prefix_sha256,
         "mapping_sha256":a.mapping_sha256,"logits_sha256":a.logits_sha256,
         "score":score,
         "caveats":["Single prefix, not independent quality or throughput",
             "Teacher/Ultra prefix bytes and EOS/native prompt must have been checked separately",
             "Valid source role is not proof of source-family decontamination",
             "Full source logits required; model's reduced GGUF quantization is a different reference",
             "High unmapped mass must be thresholded with explicit policy before KD",
             "No student quality improvement inferred from source-projection fidelity"]}
    with a.output.open("x",encoding="utf-8") as f:json.dump(result,f,indent=2)
    # stdout only aggregate evidence: no raw input or full teacher vector.
    brief={"output":str(a.output),"sha256":sha(a.output),
           "evidence":result["evidence"],"model":a.source_model,
           "unmapped_mass":score["source_unmapped_residual_mass"],
           "projected_top32_mass":score["projected_topK"]["32"]["unconditional_ordinary_mass"],
           "source_top32_retained_mass":score["source_topK_then_project"]["32"]["original_teacher_topK_retained_mass"]}
    print(json.dumps(brief,indent=2))
if __name__=="__main__":main()
