#!/usr/bin/env python3
"""Source-only WRX native Windows CPU BPE encoding profile for Mellum variants.

Provides comparative host reference, not physical N64 timing. Frozen same 2,331
source-group tuning documents, no tokenizer selection or LM model training.
"""
from __future__ import annotations
import argparse,hashlib,json,random,statistics,time,os
from pathlib import Path
from tokenizers import Tokenizer

DESIGN_SHA="4427edf42ad1e442d546f25c787ad424ecfe4e9450dae126f5006f53170f9f26"
EXPECTED={
 "mellum_selected":"cd8250ba09636b61cfd6a235a1eba55093bf717bc7c400a9dfe4c4c68d875582",
 "mellum_piece_max16":"a55c7afac9a28db93621c76bc223cbbfea68c9921e8f747a90298fc7c4dd0c49",
 "mellum_native":"6e89bdf726ef7582a728ed9df938c29533f26b0ba62bb74c9cf8cf3c2b46c5a7",
 "mellum_native_max16":"898ef18e1244be519b6e270239e342189ebd0cc30756da4e0fef6a1968068490"}
SOURCE_PIN="58548a346eb073e5132bf7d8ad17dc6971bca36ade378ca4d2bfbc49bf60da2a"

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def load_tune(design):
    if sha(design)!=DESIGN_SHA:
        raise ValueError("Original design research source changed")
    texts=[]
    for raw in design.open("r",encoding="utf-8"):
        row=json.loads(raw)
        if row.get("source_role")!="research_only_tokenizer" or not row["text"].isascii():
            raise ValueError("Research-only raw byte role/scope invalid")
        group=row["source_group_hash"]
        if int(hashlib.sha256(group.encode()).hexdigest()[:16],16)%10==0:
            texts.append(row["text"])
    if len(texts)!=2331:
        raise ValueError("Frozen groupblocked source tuning role changed")
    return texts
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--design",type=Path,required=True)
    parser.add_argument("--original-teacher",type=Path,required=True)
    parser.add_argument("--inputs",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Source-only profiler receipt is create-only")
    manifest=json.loads(args.inputs.read_text(encoding="utf-8"))
    if set(manifest)!=set(EXPECTED):
        raise ValueError("Not exactly the four Mellum student variations")
    for name,path in manifest.items():
        if sha(Path(path))!=EXPECTED[name]:
            raise ValueError("Selected source or alternative SHA changed "+name)
    if sha(args.original_teacher)!=SOURCE_PIN:
        raise ValueError("Original teacher source tokenizer SHA changed")
    txts=load_tune(args.design)
    bytes_total=sum(len(t) for t in txts)
    tok={name:Tokenizer.from_file(path) for name,path in manifest.items()}
    teacher=Tokenizer.from_file(str(args.original_teacher))
    reference=teacher.encode_batch(txts,add_special_tokens=False)
    teacher_total=sum(len(e.ids) for e in reference)
    if any(teacher.decode(enc.ids,skip_special_tokens=False)!=text
           for text,enc in zip(txts,reference)):
        raise ValueError("Original teacher text cannot decode")
    results={}
    for name,model in tok.items():
        texts=model.encode_batch(txts,add_special_tokens=False)
        if any(model.decode(e.ids,skip_special_tokens=False)!=t for t,e in zip(txts,texts)):
            raise ValueError("Candidate emitted Unicode/ASCII bytes changed: "+name)
        results[name]={"student_token_occurrences":sum(len(e.ids) for e in texts),
            "student_to_teacher_token_ratio":sum(len(e.ids) for e in texts)/teacher_total,
            "get_vocab_size":model.get_vocab_size(with_added_tokens=True),
            "source_tokenizer_json_bytes":Path(manifest[name]).stat().st_size,
            "tokenizer_profile": "source-only research design tune, not N64"}
    # Paired, permutation-balanced across methods to reduce host drift.
    # These measurements are host Python binding and Rust tokenizer time,
    # not physical N64 latency. Repeat counts recorded in full.
    timings={name:[] for name in tok}
    order=list(tok)
    for _ in range(2):
        for name in order:
            tok[name].encode_batch(txts,add_special_tokens=False)
    for turn in range(7):
        random.Random(20261102+turn).shuffle(order)
        for name in order:
            t0=time.perf_counter()
            encoded=tok[name].encode_batch(txts,add_special_tokens=False)
            elapsed=time.perf_counter()-t0
            if not encoded or elapsed<=0:
                raise ValueError("Empty/invalid profiled batch")
            timings[name].append(elapsed)
    for name in tok:
        measured=timings[name]
        med=statistics.median(measured)
        results[name].update({
            "host_seconds_7_runs":[round(x,5) for x in measured],
            "median_host_wall_s":round(med,5),
            "median_host_raw_MiB_per_s":round(bytes_total/(1<<20)/med,3),
            "min_host_raw_MiB_per_s":round(bytes_total/(1<<20)/max(measured),3),
            "max_host_raw_MiB_per_s":round(bytes_total/(1<<20)/min(measured),3)})
    report={"schema":"t64-wrx-native-mellum-tokenizer-encoding-only-benchmark-v1",
       "host":"WRX80 native Windows CPU/Python/Tokenizers binding",
       "source_role":"REUSED_PRIVATE_RESEARCH_DESIGN_TUNE_NOT_TRAIN_WEIGHTS",
       "tune_docs":len(txts),"source_bytes":bytes_total,
       "source_native_teacher_tokens":teacher_total,
       "gpu_used":False,
       "real_teacher_logits_scored":False,
       "student_weights_trained":False,
       "not_N64_physical_or_QAT":True,
       "timing_not_used_for_model_selection":True,
       "iterations":7,"warmups":2,"student":results}
    args.output.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print("MELLUM_HOST_ENCODER_PROFILE_OK",json.dumps({
        "doc_count":len(txts),
        "models":[{"name":name,"student_tokens":result["student_token_occurrences"],
                  "median_MiBs":result["median_host_raw_MiB_per_s"]} for name,result in results.items()],
        "aggregate_sha256":sha(args.output)},sort_keys=True))
if __name__=="__main__":main()
