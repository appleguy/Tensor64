#!/usr/bin/env python3
"""One-shot preregistered native Mellum merge-closure BPE with max raw 16 bytes.

Research-only. Original teacher/student immutable. Native Windows CPU.
"""
from __future__ import annotations
import argparse,copy,hashlib,json,os,sys,time
from collections import Counter
from pathlib import Path
from tokenizers import Tokenizer
import geometry
import studio
import mellum_merge_challenger as prior
import merge_optimizer

HERE=Path(__file__).resolve().parent
PREREG_PIN="2251e5742bee7daa31a0db236eafc8374161618e497bfaa3011aa8b8513209af"
UNCAPPED_PIN="6e89bdf726ef7582a728ed9df938c29533f26b0ba62bb74c9cf8cf3c2b46c5a7"
PROFILE="frequency_closure"
MAX_RAW=16

def parse_merge(item):
    if isinstance(item,list) and len(item)==2:return item[0],item[1]
    if isinstance(item,str) and " " in item:return item.split(" ",1)
    raise ValueError("Original teacher merge format unknown")

def filtered_original(parent):
    original=parent["model"]["merges"]
    raw_merges=[]
    removed=Counter()
    for pair in original:
        a,b=parse_merge(pair)
        complete=a+b
        try:
            raw=bytes(geometry.BYTE_INVERSE[ch] for ch in complete)
        except KeyError:
            raw=None
        if raw is None:
            raw_merges.append(pair)
            continue
        if len(raw)>MAX_RAW:
            removed["source_merge_longer_than_16"]+=1
            continue
        raw_merges.append(pair)
    # preserve ORIGINAL original byte base IDs and BPE pretokenization.
    new=copy.deepcopy(parent)
    new["model"]["merges"]=raw_merges
    if len(raw_merges)+256<16382:
        raise ValueError("Insufficient original teacher merges after 16-byte cap")
    return new,dict(removed)

def score_against_uncapped(candidate,native,controls,tune,original,uncapped):
    result=Counter()
    for row in tune:
        t=row["text"]
        native_pieces=studio.get_teacher_pieces(native,controls,t)
        new=studio.student_pieces(candidate,t)
        old=studio.student_pieces(original,t)
        higher=studio.student_pieces(uncapped,t)
        teacher_boundaries=studio.endpos(native_pieces)
        result["docs"]+=1
        result["teacher_tokens"]+=len(native_pieces)
        result["original_tokens"]+=len(old)
        result["uncapped_tokens"]+=len(higher)
        result["capped_tokens"]+=len(new)
        result["teacher_aligned_original"]+=len(teacher_boundaries&studio.endpos(old))
        result["teacher_aligned_uncapped"]+=len(teacher_boundaries&studio.endpos(higher))
        result["teacher_aligned_capped"]+=len(teacher_boundaries&studio.endpos(new))
        result["capped_fewer_than_teacher_docs"]+=int(len(new)<len(native_pieces))
        result["uncapped_fewer_than_teacher_docs"]+=int(len(higher)<len(native_pieces))
    if result["docs"]!=2331:
        raise ValueError("Original source-group tuning split changed")
    cs_c=result["teacher_aligned_capped"]/result["capped_tokens"]
    cs_u=result["teacher_aligned_uncapped"]/result["uncapped_tokens"]
    inflation=result["capped_tokens"]/result["uncapped_tokens"]-1
    return {**dict(result),
        "capped_C_s":cs_c,
        "uncapped_C_s":cs_u,
        "selected_V2_C_s":result["teacher_aligned_original"]/result["original_tokens"],
        "capped_minus_uncapped_pp":100*(cs_c-cs_u),
        "student_inflation_over_uncapped":inflation,
        "cap_and_token_inflation_gate_pass":cs_c>=cs_u-0.0015 and inflation<=.01,
    }

def firsthop_coverage(source,parent_child):
    original_vocab=source["model"]["vocab"]
    specs={"controls":[0,28],"source_kind":"hf_bytelevel_bpe"}
    trie=geometry.trie_from_raw(geometry.student_raw_pieces(parent_child))
    incoming=set()
    residual=0
    n=0
    for native_id,raw in geometry.hf_native_ordinary(specs,source):
        n+=1
        if raw is None:
            residual+=1
            continue
        student_id,_=geometry.longest_prefix(trie,raw)
        if student_id is None:residual+=1
        else:
            if not 2<=student_id<16384:raise ValueError("Unexpected source control")
            incoming.add(student_id)
    if n!=98304:raise ValueError("Incorrect original teacher full output width")
    return {"native_source_output_ids":n,
            "native_residual_class_count":residual,
            "ordinary_student_ids_without_firsthop":16382-len(incoming),
            "ordinary_student_ids_with_firsthop":len(incoming)}

def main():
    parser=argparse.ArgumentParser()
    for name in ("source","baseline","uncapped","design","output","prereg"):
        parser.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():raise FileExistsError("Write-once research output exists")
    if (geometry.sha256_file(args.prereg)!=PREREG_PIN or
        geometry.sha256_file(args.source)!=studio.MELLUM_SOURCE_PIN or
        geometry.sha256_file(args.baseline)!=studio.ORIGINAL_STUDENT_PIN or
        geometry.sha256_file(args.uncapped)!=UNCAPPED_PIN or
        geometry.sha256_file(args.design)!=studio.DESIGN_PIN):
        raise ValueError("Source original, competitor or preregistration SHA changed")
    start=time.monotonic()
    train,tune=studio.read_design(args.design)
    teacher,controls=studio.original_source(args.source)
    original=json.loads(args.source.read_text(encoding="utf-8"))
    parent,exclusions=filtered_original(original)
    freq,frequency_receipt=prior.source_freq(train,teacher,controls)
    child,doc,constructed=merge_optimizer.optimize(parent,prior.helper,freq,PROFILE)
    geom=prior.validate_candidate(child,doc,original)
    if geom["max_raw_token_length"]>MAX_RAW:
        raise ValueError("Native teacher-original merge cap did not hold")
    orig=Tokenizer.from_file(str(args.baseline))
    before=Tokenizer.from_file(str(args.uncapped))
    measure=score_against_uncapped(child,teacher,controls,tune,orig,before)
    onehop=firsthop_coverage(original,doc)
    passed=(measure["cap_and_token_inflation_gate_pass"] and
            onehop["ordinary_student_ids_without_firsthop"]==0 and
            onehop["native_residual_class_count"]==29 and
            geom["max_raw_token_length"]<=16)
    result={
        "schema":"t64-mellum-native-merge-frequency-cap16-research-v1",
        "preregistration_sha256":PREREG_PIN,
        "source_native_sha256":studio.MELLUM_SOURCE_PIN,
        "selected_V2_sha256":studio.ORIGINAL_STUDENT_PIN,
        "uncapped_merge_challenger_sha256":UNCAPPED_PIN,
        "design_research_source_sha256":studio.DESIGN_PIN,
        "train_source_groupblocked_count":len(train),
        "tune_source_groupblocked_count":len(tune),
        "source_native_merge_length_filter":exclusions,
        "source_frequency_counts":frequency_receipt,
        "optimizer_profile":PROFILE,
        "optimizer_construction":constructed,
        "candidate_structural":geom,
        "firsthop_original_native_full_head":onehop,
        "design_tune_metrics":measure,
        "preregistered_research_gate_pass":passed,
        "independent_tuning_confirmed":False,
        "native_teacher_posterior_scored":False,
        "source_model_weights_loaded":False,
        "student_embeddings_output_heads_trained":False,
        "student_LM_training_rights_qualified":False,
        "GPU_used":False,
        "elapsed_seconds":round(time.monotonic()-start,3),
    }
    prior_mask=os.umask(0o077)
    try:
        args.output.mkdir(mode=0o700,parents=True,exist_ok=False)
    finally:os.umask(prior_mask)
    target=args.output/"Mellum2_NATIVE_MERGE_MAX16_ASCII16K_UNTRAINED.tokenizer.json"
    with target.open("x",encoding="utf-8") as f:
        json.dump(doc,f,ensure_ascii=False,sort_keys=True)
        f.write("\n")
    if Tokenizer.from_file(str(target)).get_vocab_size(with_added_tokens=True)!=16384:
        raise ValueError("Child original serialization broken")
    result["candidate_student_sha256"]=geometry.sha256_file(target)
    aggregate=args.output/"AGGREGATE.json"
    with aggregate.open("x",encoding="utf-8") as f:
        json.dump(result,f,indent=2,sort_keys=True);f.write("\n")
    print("MELLUM_NATIVE_MAX16_RESEARCH_COMPLETED",json.dumps({
        "candidate_sha256":result["candidate_student_sha256"],
        "aggregate_sha256":geometry.sha256_file(aggregate),
        "max_length":geom["max_raw_token_length"],
        "delta_Cs_pp":measure["capped_minus_uncapped_pp"],
        "token_inflation_pct":100*measure["student_inflation_over_uncapped"],
        "zero_firsthop":onehop["ordinary_student_ids_without_firsthop"],
        "preregistered_gate_pass":passed},sort_keys=True))
if __name__=="__main__":
    main()
