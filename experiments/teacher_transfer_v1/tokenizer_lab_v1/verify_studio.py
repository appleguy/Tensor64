#!/usr/bin/env python3
"""Independent WRX-native source-student bounded-BPE check, no model training."""
from __future__ import annotations
import argparse,hashlib,json
from collections import Counter
from pathlib import Path
from tokenizers import Tokenizer
import geometry as g

DESIGN_SHA="4427edf42ad1e442d546f25c787ad424ecfe4e9450dae126f5006f53170f9f26"
MELLUM_SHA="58548a346eb073e5132bf7d8ad17dc6971bca36ade378ca4d2bfbc49bf60da2a"
BASELINE_SHA="cd8250ba09636b61cfd6a235a1eba55093bf717bc7c400a9dfe4c4c68d875582"
def endpoints(tokens):
    n=0
    ends=set()
    for token in tokens:
        n+=len(token)
        ends.add(n)
    return ends
def bytelevel_tokens(tokenizer,text):
    tokens=tokenizer.encode(text,add_special_tokens=False).tokens
    raw=[bytes(g.BYTE_INVERSE[c] for c in t) for t in tokens]
    if b"".join(raw)!=text.encode("ascii"):
        raise ValueError("ByteLevel original/new tokenizer cannot reconstruct source")
    return raw
def main():
    parser=argparse.ArgumentParser()
    for name in ("design","source","baseline","candidate","aggregate"):
        parser.add_argument("--"+name,type=Path,required=True)
    args=parser.parse_args()
    source=Tokenizer.from_file(str(args.source))
    baseline=Tokenizer.from_file(str(args.baseline))
    candidate=Tokenizer.from_file(str(args.candidate))
    if g.sha256_file(args.design)!=DESIGN_SHA or \
       g.sha256_file(args.source)!=MELLUM_SHA or \
       g.sha256_file(args.baseline)!=BASELINE_SHA:
        raise ValueError("One original reference source changed")
    receipt=json.loads(args.aggregate.read_text())
    if receipt.get("schema")!="t64-tokenizer-studio-mellum-max16-v1" or \
       receipt.get("candidate_student_sha256")!=g.sha256_file(args.candidate) or \
       receipt.get("source_data_rights_for_model_weights") is not False or \
       receipt.get("GPU_used") is not False:
        raise ValueError("Private candidate or source-role receipt inconsistent")
    cdoc=json.loads(args.candidate.read_text(encoding="utf-8"))
    pieces=g.student_raw_pieces(cdoc)
    if len(pieces)!=16382 or max(map(len,pieces))>16:
        raise ValueError("Optimized candidate not bounded 16K")
    seen=set()
    counter=Counter()
    for rawline in args.design.open("r",encoding="utf-8"):
        row=json.loads(rawline)
        if row.get("source_role")!="research_only_tokenizer" or not row.get("text","").isascii():
            raise ValueError("Source role/ASCII invalid")
        family=row["source_group_hash"]
        # Independent disjoint source-group rule, no producer module import.
        is_tune=int(hashlib.sha256(family.encode()).hexdigest()[:16],16)%10==0
        if not is_tune:continue
        text=row["text"]
        s=bytelevel_tokens(source,text)
        b=bytelevel_tokens(baseline,text)
        t=bytelevel_tokens(candidate,text)
        ses=endpoints(s)
        counter["docs"]+=1
        counter["teacher_tokens"]+=len(s)
        counter["baseline_tokens"]+=len(b)
        counter["candidate_tokens"]+=len(t)
        counter["teacher_aligned_baseline"]+=len(ses&endpoints(b))
        counter["teacher_aligned_candidate"]+=len(ses&endpoints(t))
        counter["candidate_shorter_teacher_docs"]+=int(len(t)<len(s))
        counter["baseline_shorter_teacher_docs"]+=int(len(b)<len(s))
    expected=receipt["design_tune_comparison"]
    aliases={
      "docs":"docs","teacher_tokens":"source_tokens","baseline_tokens":"original_tokens",
      "candidate_tokens":"candidate_tokens","teacher_aligned_baseline":"original_aligned",
      "teacher_aligned_candidate":"candidate_aligned",
      "candidate_shorter_teacher_docs":"candidate_fewer_than_teacher_docs",
      "baseline_shorter_teacher_docs":"original_fewer_than_teacher_docs"}
    for ours,theirs in aliases.items():
        if counter[ours]!=expected[theirs]:
            raise ValueError("Independent tuning source byte-count mismatch: "+ours)
    if counter["docs"]!=2331:
        raise ValueError("Original source-group tuning partition drift")
    print("INDEPENDENT_WRX_TOKENIZER_STUDIO_OK",json.dumps({
        "candidate_sha256":g.sha256_file(args.candidate),
        "aggregate_sha256":g.sha256_file(args.aggregate),
        "max_token_length":max(map(len,pieces)),
        "tune_docs":counter["docs"],
        "candidate_Cs":counter["teacher_aligned_candidate"]/counter["candidate_tokens"],
        "original_Cs":counter["teacher_aligned_baseline"]/counter["baseline_tokens"],
        "native_teacher_context_matched":True,
        "language_model_weights_trained":False},sort_keys=True))
if __name__=="__main__":main()
