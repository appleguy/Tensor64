#!/usr/bin/env python3
"""WRX-native source-merge subset challenger, preregistered research only.

Uses the unchanged Tensor64 original dependency-closed native merge optimizer.
Original teacher source/tokenizer and prior selected student are never mutated.
"""
from __future__ import annotations
import argparse,hashlib,json,os,sys,time
from collections import Counter
from pathlib import Path
from tokenizers import Tokenizer

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import geometry
import studio

SRC=HERE.parent/"precision_runtime_20261102/model_specific_merge_optimization_v1"
HELPER=HERE.parent/"precision_runtime_20261101/ascii16k_constrained_v1"
sys.path.insert(0,str(SRC))
sys.path.insert(0,str(HELPER))
import merge_optimizer
import run as helper

PROFILES=("rank_asc","frequency_closure","length_closure")
PREREG_SHA="ed2c4e6b1619c2cfb31960b0d17b659a86afbe144ad1117521f6a6b51e8f0a66"

def source_freq(train,teacher,controls):
    freq=Counter()
    info=Counter()
    for row in train:
        txt=row["text"]
        if row.get("source_role")!="research_only_tokenizer" or not txt.isascii():
            raise ValueError("Research source role or ASCII changed")
        try:
            raw=studio.get_teacher_pieces(teacher,controls,txt)
            enc=teacher.encode(txt,add_special_tokens=False)
            if len(raw)!=len(enc.tokens):
                raise ValueError("Native output positions changed")
        except (ValueError,KeyError):
            info["excluded_docs"]+=1
            continue
        family=row["source_dataset"]
        if family not in studio.DOMAIN_PRIORS:
            raise ValueError("Unexpected original source group")
        weight=studio.DOMAIN_PRIORS[family]
        info["eligible_docs"]+=1
        for piece,bytestring in zip(enc.tokens,raw):
            if len(bytestring)>1 and bytestring.isascii():
                freq[piece]+=weight
                info["weighted_piece_events"]+=1
    if info["eligible_docs"]<.99*len(train):
        raise ValueError("Too many original native source exclusions")
    if len(freq)<16126:
        raise ValueError("Underpopulated teacher-emitted native pieces")
    return freq,dict(info)

def boundary_measure(tok,teacher,controls,rows,original_student):
    counts=Counter()
    for row in rows:
        txt=row["text"]
        source=studio.get_teacher_pieces(teacher,controls,txt)
        child=studio.student_pieces(tok,txt)
        baseline=studio.student_pieces(original_student,txt)
        if any(not item for item in child):
            raise ValueError("New student emitted empty piece")
        te=studio.endpos(source)
        se=studio.endpos(child)
        be=studio.endpos(baseline)
        counts["docs"]+=1
        counts["teacher_tokens"]+=len(source)
        counts["new_tokens"]+=len(child)
        counts["baseline_tokens"]+=len(baseline)
        counts["new_aligned"]+=len(te&se)
        counts["baseline_aligned"]+=len(te&be)
        counts["student_fewer_teacher_docs"]+=int(len(child)<len(source))
    if counts["docs"]!=2331:
        raise ValueError("Frozen groupblocked design tune changed")
    n=counts["new_tokens"]
    b=counts["baseline_tokens"]
    c_s=counts["new_aligned"]/n
    base_c_s=counts["baseline_aligned"]/b
    ratio=b/n
    return {**dict(counts),
            "C_s":c_s,
            "baseline_C_s":base_c_s,
            "delta_C_s_percentage_points":100*(c_s-base_c_s),
            "new_to_teacher_tokens":n/counts["teacher_tokens"],
            "candidate_token_inflation_vs_base":n/b-1,
            "selection_score":c_s+0.25*(ratio-1),
            "baseline_selection_score":base_c_s,
            "structural_gate_pass":c_s>=base_c_s-0.005 and n<=b*1.06}

def validate_candidate(tokenizer,doc,teacher_source):
    raw=geometry.student_raw_pieces(doc)
    if len(raw)!=16382 or len(doc["model"]["merges"])!=16126 or len(doc["added_tokens"])!=2:
        raise ValueError("Candidate not exactly ASCII16K")
    if doc.get("normalizer") is not None:
        raise ValueError("Unexpected normalizer")
    if doc.get("pre_tokenizer")!=teacher_source.get("pre_tokenizer"):
        raise ValueError("Original native pretokenizer not preserved")
    if doc.get("post_processor") is not None:
        raise ValueError("Original native special-token postprocessor retained")
    for text in ("A\x00B","é e\u0301","東京","😀"," abc 13\n","def f(x): return x+1"):
        encoded=tokenizer.encode(text,add_special_tokens=False)
        if tokenizer.decode(encoded.ids,skip_special_tokens=False)!=text:
            raise ValueError("Candidate Unicode exact-byte roundtrip broken")
    return {"max_raw_token_length":max(map(len,raw)),
            "source_native_pretokenizer_kept":True,
            "student_ordinary_raw_ASCII":True}

def main():
    p=argparse.ArgumentParser()
    for name in ("source","design","baseline","output"):
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--prereg-sha",required=True)
    args=p.parse_args()
    if args.output.exists():
        raise FileExistsError("Research outputs are write-once, do not retry over prior artifacts")
    if args.prereg_sha!=PREREG_SHA or geometry.sha256_file(HERE/"MELLUM_MERGE_CHALLENGER_PREREG.md")!=PREREG_SHA:
        raise ValueError("Preregistered hypothesis changed")
    if (geometry.sha256_file(args.source)!=studio.MELLUM_SOURCE_PIN or
        geometry.sha256_file(args.baseline)!=studio.ORIGINAL_STUDENT_PIN or
        geometry.sha256_file(args.design)!=studio.DESIGN_PIN):
        raise ValueError("Source/selected student artifacts changed")
    start=time.monotonic()
    train,tune=studio.read_design(args.design)
    teacher,controls=studio.original_source(args.source)
    parent=json.loads(args.source.read_text(encoding="utf-8"))
    prior=Tokenizer.from_file(str(args.baseline))
    freq,counts=source_freq(train,teacher,controls)
    results={}
    selected=None
    for profile in PROFILES:
        candidate,doc,metadata=merge_optimizer.optimize(parent,helper,freq,profile)
        geom=validate_candidate(candidate,doc,parent)
        scoring=boundary_measure(candidate,teacher,controls,tune,prior)
        results[profile]={"scores":scoring,"structural":geom,"construction":metadata}
        order=(scoring["selection_score"],scoring["C_s"],-scoring["new_tokens"],-PROFILES.index(profile))
        if selected is None or order>selected[0]:
            selected=(order,profile,doc)
        print("MERGE_PROFILE_COMPLETE",json.dumps({
            "profile":profile,"C_s":round(scoring["C_s"],6),
            "score":round(scoring["selection_score"],6),
            "student_to_teacher":round(scoring["new_to_teacher_tokens"],6),
            "inflation_pct":round(100*scoring["candidate_token_inflation_vs_base"],6),
            "gate":scoring["structural_gate_pass"],
            "elapsed":round(time.monotonic()-start,2)},sort_keys=True),flush=True)
    _,profile,doc=selected
    import os
    mask=os.umask(0o077)
    try:args.output.mkdir(parents=True,mode=0o700,exist_ok=False)
    finally:os.umask(mask)
    student_file=args.output/"Mellum2_NATIVE_MERGE_ASCII16K_UNTRAINED.tokenizer.json"
    with student_file.open("x",encoding="utf-8") as f:
        json.dump(doc,f,ensure_ascii=False,sort_keys=True);f.write("\n")
    if Tokenizer.from_file(str(student_file)).get_vocab_size(with_added_tokens=True)!=16384:
        raise ValueError("Serialized student width drift")
    result={"schema":"t64-mellum-native-merge-subset-design-challenger-v1",
            "original_native_source_SHA256":studio.MELLUM_SOURCE_PIN,
            "prior_selected_student_SHA256":studio.ORIGINAL_STUDENT_PIN,
            "research_source_design_SHA256":studio.DESIGN_PIN,
            "prereg_SHA256":PREREG_SHA,
            "train_examples":len(train),"tune_examples":len(tune),
            "weighted_native_piece_frequency":counts,
            "chosen_profile":profile,"profile_results":results,
            "chosen_candidate_tokenizer_SHA256":geometry.sha256_file(student_file),
            "research_only_not_model_training_authorized":True,
            "actual_teacher_logits_used":False,"GPU_used":False,
            "student_model_weights_trained":False,
            "fresh_lockbox_confirmation":False,
            "original_selected_student_unchanged":True,
            "cpu_wall_seconds":round(time.monotonic()-start,3)}
    receipt=args.output/"AGGREGATE.json"
    with receipt.open("x",encoding="utf-8") as f:
        json.dump(result,f,sort_keys=True,indent=2);f.write("\n")
    print("MELLUM_MERGE_CHALLENGER_COMPLETE",json.dumps({
        "selected":profile,"selected_sha":result["chosen_candidate_tokenizer_SHA256"],
        "selected_pass":results[profile]["scores"]["structural_gate_pass"],
        "aggregate_sha256":geometry.sha256_file(receipt)},sort_keys=True),flush=True)

if __name__=="__main__":
    main()
