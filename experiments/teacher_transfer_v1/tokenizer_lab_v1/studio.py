#!/usr/bin/env python3
"""Native-Windows-capable, source-conditioned ASCII16K BPE experiment runner.

First frozen experiment: Mellum2 max-16 learned token vs original unlimited.
No LM student training, teacher model inference, private data publication or GPU.
Run with venv containing HF tokenizers (Rust) and 6 Rayon workers on WRX.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import time

from tokenizers import Tokenizer,models,pre_tokenizers,decoders,trainers
import geometry

DESIGN_PIN="4427edf42ad1e442d546f25c787ad424ecfe4e9450dae126f5006f53170f9f26"
MELLUM_SOURCE_PIN="58548a346eb073e5132bf7d8ad17dc6971bca36ade378ca4d2bfbc49bf60da2a"
ORIGINAL_STUDENT_PIN="cd8250ba09636b61cfd6a235a1eba55093bf717bc7c400a9dfe4c4c68d875582"
DOMAIN_PRIORS={"fineweb":1.5,"dclm":1.4,"cosmopedia":0.9,"finemath":0.6}
TRAIN_COUNT=20499
TUNE_COUNT=2331
MAX_TOKENS_PER_DOCUMENT=96
SOURCE_SAMPLE_MOD=3

def read_design(path:Path):
    if geometry.sha256_file(path)!=DESIGN_PIN:
        raise ValueError("Original research design source SHA mismatch")
    group_to_tune={}
    train=[];tune=[]
    for line in path.open("r",encoding="utf-8"):
        row=json.loads(line)
        if row.get("source_role")!="research_only_tokenizer" or \
           row.get("diagnostic_split")!="design" or \
           not row.get("text","").isascii():
            raise ValueError("Source-role/raw-ASCII design split violated")
        group=row["source_group_hash"]
        if group not in group_to_tune:
            group_to_tune[group]=int(hashlib.sha256(group.encode()).hexdigest()[:16],16)%10==0
        (tune if group_to_tune[group] else train).append(row)
    if len(train)!=TRAIN_COUNT or len(tune)!=TUNE_COUNT:
        raise ValueError("Frozen source group split changed")
    if {r["source_group_hash"] for r in train}&{r["source_group_hash"] for r in tune}:
        raise ValueError("Source-family leakage across roles")
    return train,tune

def original_source(path:Path):
    if geometry.sha256_file(path)!=MELLUM_SOURCE_PIN:
        raise ValueError("Original Mellum native tokenizer SHA changed")
    doc=json.loads(path.read_text(encoding="utf-8"))
    control={0,28}|{int(x["id"]) for x in doc.get("added_tokens",[]) if x.get("special")}
    tok=Tokenizer.from_file(str(path))
    return tok,control

def get_teacher_pieces(tok,controls,text):
    enc=tok.encode(text,add_special_tokens=False)
    if any(i in controls for i in enc.ids):
        raise ValueError("Unexpected original source special emitted")
    if tok.decode(enc.ids,skip_special_tokens=False)!=text:
        raise ValueError("Original native full-text decoder not byte-exact")
    try:
        raw=[bytes(geometry.BYTE_INVERSE[x] for x in glyph) for glyph in enc.tokens]
    except KeyError as e:
        raise ValueError("Original native piece not ByteLevel") from e
    if not raw or any(not p or not p.isascii() for p in raw) or b"".join(raw)!=text.encode("ascii"):
        raise ValueError("Original native individual-piece reconstruction failed")
    return raw

def training_native_piece_iterator(train,teacher,control,counts):
    for row in train:
        doc_hash=row["source_doc_hash"]
        if int(hashlib.sha256(doc_hash.encode()).hexdigest()[:16],16)%SOURCE_SAMPLE_MOD:
            continue
        counts["sampled_train_docs"]+=1
        try:
            pieces=get_teacher_pieces(teacher,control,row["text"])
        except ValueError:
            counts["excluded_original_source_docs"]+=1
            continue
        if len(pieces)>MAX_TOKENS_PER_DOCUMENT:
            rng=random.Random(int(doc_hash[:16],16))
            indices=sorted(rng.sample(range(len(pieces)),MAX_TOKENS_PER_DOCUMENT))
            pieces=[pieces[i] for i in indices]
        if row["source_dataset"] not in DOMAIN_PRIORS:
            raise ValueError("Undocumented original source family")
        reps=max(1,round(2*DOMAIN_PRIORS[row["source_dataset"]]))
        for piece in pieces:
            segment=piece.decode("ascii")
            for _ in range(reps):
                counts["native_piece_examples"]+=1
                yield segment

def endpos(parts):
    curr=0
    res=set()
    for piece in parts:
        curr+=len(piece)
        res.add(curr)
    return res

def student_pieces(tok,text):
    enc=tok.encode(text,add_special_tokens=False)
    try:
        pieces=[bytes(geometry.BYTE_INVERSE[x] for x in p) for p in enc.tokens]
    except KeyError as e:
        raise ValueError("New candidate emitted invalid ByteLevel glyph") from e
    if b"".join(pieces)!=text.encode("ascii"):
        raise ValueError("Student byte reconstruction changed")
    return pieces

def candidate_validate(doc,tokenizer,max_length):
    raw=geometry.student_raw_pieces(doc)
    merges=doc["model"]["merges"]
    if len(merges)!=16126 or doc.get("normalizer") is not None or \
       tokenizer.get_vocab_size(with_added_tokens=True)!=16384:
        raise ValueError("16K, raw merge or normalizer invariant failed")
    if max(map(len,raw))>max_length:
        raise ValueError("Learned raw-BPE token length exceeds predeclared maximum")
    for text in ("A\0B","東京","é e\u0301","😀"," A \t\nB", "def main(): return 1"):
        enc=tokenizer.encode(text,add_special_tokens=False)
        if tokenizer.decode(enc.ids,skip_special_tokens=False)!=text:
            raise ValueError("Unicode byte fallback regression")
    # Independent topological ancestry verification, not just serialized size.
    present=set(geometry.BYTE_INVERSE)
    for merge in merges:
        left,right=(merge.split(" ",1) if isinstance(merge,str) else merge)
        if left not in present or right not in present or left+right not in doc["model"]["vocab"]:
            raise ValueError("BPE merger graph is not dependency-closed/topological")
        present.add(left+right)
    if len(present)!=16382:
        raise ValueError("Learned merge graph does not reach all ordinary IDs")
    return raw

def tune_compare(teacher,control,new,original,rows):
    counter=Counter()
    for row in rows:
        text=row["text"]
        tp=get_teacher_pieces(teacher,control,text)
        sp=student_pieces(new,text)
        op=student_pieces(original,text)
        te=endpos(tp)
        se=endpos(sp)
        oe=endpos(op)
        counter["docs"]+=1
        counter["bytes"]+=len(text.encode("ascii"))
        counter["source_tokens"]+=len(tp)
        counter["candidate_tokens"]+=len(sp)
        counter["original_tokens"]+=len(op)
        counter["candidate_aligned"]+=len(se&te)
        counter["original_aligned"]+=len(oe&te)
        counter["candidate_fewer_than_teacher_docs"]+=int(len(sp)<len(tp))
        counter["original_fewer_than_teacher_docs"]+=int(len(op)<len(tp))
        counter["candidate_fewer_than_original_docs"]+=int(len(sp)<len(op))
    if counter["docs"]!=TUNE_COUNT:
        raise ValueError("Frozen tuning count changed")
    cs=counter["candidate_aligned"]/counter["candidate_tokens"]
    ref=counter["original_aligned"]/counter["original_tokens"]
    inflation=counter["candidate_tokens"]/counter["original_tokens"]-1
    pass_gate=(cs>=ref-0.01 and inflation<=0.03 and
               counter["candidate_fewer_than_teacher_docs"]<=counter["original_fewer_than_teacher_docs"])
    return {**dict(counter),
      "candidate_boundary_C_s":cs,"reference_boundary_C_s":ref,
      "candidate_minus_reference_C_s_percentage_points":100*(cs-ref),
      "candidate_token_inflation_fraction":inflation,
      "candidate_student_to_native_token_ratio":counter["candidate_tokens"]/counter["source_tokens"],
      "predeclared_structural_gate_pass":pass_gate,
      "independent_fresh_confirmation":False}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--design",type=Path,required=True)
    parser.add_argument("--reference",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--max-length",type=int,default=16,choices=(16,))
    parser.add_argument("--prereg-sha",required=True)
    args=parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Output is private, write-once, and cannot be overwritten")
    prereg=Path(__file__).with_name("STUDIO_PREREG.md")
    if geometry.sha256_file(prereg)!=args.prereg_sha:
        raise ValueError("Preregistered experiment document changed")
    if geometry.sha256_file(args.reference)!=ORIGINAL_STUDENT_PIN:
        raise ValueError("Original selected new Mellum student changed")
    if args.max_length!=16:
        raise ValueError("Max length changed after preregistration")
    start=time.monotonic()
    train,tune=read_design(args.design)
    native,controls=original_source(args.source)
    baseline=Tokenizer.from_file(str(args.reference))
    original_model=json.loads(args.reference.read_text(encoding="utf-8"))
    old_max=max(map(len,geometry.student_raw_pieces(original_model)))
    if old_max<=args.max_length:
        raise ValueError("No new bounded-length hypothesis over current baseline")
    eos=next(k for k,v in original_model["model"]["vocab"].items() if v==0)
    pad=next(k for k,v in original_model["model"]["vocab"].items() if v==1)
    counter=Counter()
    new=Tokenizer(models.BPE(unk_token=None))
    new.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False,use_regex=False)
    new.decoder=decoders.ByteLevel()
    trainer=trainers.BpeTrainer(vocab_size=16384,min_frequency=2,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        special_tokens=[eos,pad],max_token_length=args.max_length,show_progress=False)
    new.train_from_iterator(training_native_piece_iterator(train,native,controls,counter),trainer=trainer)
    doc=json.loads(new.to_str())
    validate=candidate_validate(doc,new,args.max_length)
    if counter["sampled_train_docs"]<3000 or counter["native_piece_examples"]<200000:
        raise ValueError("Underpopulated source-native tokenizer training cohort")
    if counter["excluded_original_source_docs"]>counter["sampled_train_docs"]*.01:
        raise ValueError("Excess original native source exclusions")
    tuning=tune_compare(native,controls,new,baseline,tune)
    record={"schema":"t64-tokenizer-studio-mellum-max16-v1",
      "source_role":"PRIVATE_RESEARCH_ONLY_TOKENIZER_DESIGN",
      "hypothesis":"max16 learned BPE piece vs original unlimited student",
      "precommitted_prereg_sha256":args.prereg_sha,
      "selected_original_student_sha256":ORIGINAL_STUDENT_PIN,
      "original_native_tokenizer_sha256":MELLUM_SOURCE_PIN,
      "design_input_sha256":DESIGN_PIN,
      "group_blocked_train":len(train),"group_blocked_tune":len(tune),
      "training_sample_counts":dict(counter),"design_tune_comparison":tuning,
      "original_max_token_length":old_max,
      "candidate_max_token_length":max(map(len,validate)),
      "candidate_ordinary_vocab":len(validate),
      "student_LM_weights_trained":False,"teacher_model_used":False,
      "actual_model_logits_used":False,"GPU_used":False,
      "original_Groot_reactivated":False,
      "source_data_rights_for_model_weights":False,
      "fresh_lockbox_confirmation":False,
      "elapsed_seconds":round(time.monotonic()-start,3)}
    import os
    prior=os.umask(0o077)
    try:
        args.output.mkdir(mode=0o700,parents=True,exist_ok=False)
    finally:os.umask(prior)
    student_path=args.output/"Mellum2_MAX16_ASCII16K_STUDENT_UNTRAINED.tokenizer.json"
    student_path.write_text(json.dumps(doc,ensure_ascii=False,sort_keys=True)+"\n",encoding="utf-8")
    if Tokenizer.from_file(str(student_path)).get_vocab_size(with_added_tokens=True)!=16384:
        raise ValueError("Private student artifact readback failed")
    record["candidate_student_sha256"]=geometry.sha256_file(student_path)
    report_path=args.output/"AGGREGATE.json"
    report_path.write_text(json.dumps(record,sort_keys=True,indent=2)+"\n",encoding="utf-8")
    print("STUDIO_MAX16_OK",json.dumps({"student_sha":record["candidate_student_sha256"],
         "aggregate_sha":geometry.sha256_file(report_path),
         "structural_gate_pass":tuning["predeclared_structural_gate_pass"],
         "Cs_delta_pp":round(tuning["candidate_minus_reference_C_s_percentage_points"],5),
         "token_inflation_pct":round(100*tuning["candidate_token_inflation_fraction"],5),
         "elapsed_seconds":record["elapsed_seconds"]},sort_keys=True))

if __name__=="__main__":
    main()
