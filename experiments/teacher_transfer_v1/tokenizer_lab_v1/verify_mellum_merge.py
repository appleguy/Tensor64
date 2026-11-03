#!/usr/bin/env python3
"""Independent native Mellum BPE source-merge challenger verifier.

No calls to optimizer or studio producer. Strict byte/merge/role/score checks.
"""
from __future__ import annotations
import argparse,hashlib,json
from collections import Counter
from pathlib import Path
from tokenizers import Tokenizer
import geometry as g

PIN_DESIGN="4427edf42ad1e442d546f25c787ad424ecfe4e9450dae126f5006f53170f9f26"
PIN_SOURCE="58548a346eb073e5132bf7d8ad17dc6971bca36ade378ca4d2bfbc49bf60da2a"
PIN_BASE="cd8250ba09636b61cfd6a235a1eba55093bf717bc7c400a9dfe4c4c68d875582"
PIN_PREREG="ed2c4e6b1619c2cfb31960b0d17b659a86afbe144ad1117521f6a6b51e8f0a66"
PROFILES=("rank_asc","frequency_closure","length_closure")
def toks(tok,text):
    enc=tok.encode(text,add_special_tokens=False)
    raw=[bytes(g.BYTE_INVERSE[x] for x in p) for p in enc.tokens]
    if b"".join(raw)!=text.encode("ascii"):
        raise RuntimeError("Teacher/source/child token surface no longer exact")
    return raw
def endpoints(tokens):
    cumulative=0
    ends=set()
    for piece in tokens:
        cumulative+=len(piece)
        ends.add(cumulative)
    return ends
def load(name,path,pin):
    if g.sha256_file(path)!=pin:raise RuntimeError(name+" original SHA changed")
    return Tokenizer.from_file(str(path)),json.loads(path.read_text(encoding="utf-8"))
def validate_candidate(candidate_doc,source_doc):
    raw=g.student_raw_pieces(candidate_doc)
    if len(candidate_doc["model"]["merges"])!=16126:
        raise RuntimeError("16,126 learned merges violated")
    if candidate_doc.get("pre_tokenizer")!=source_doc.get("pre_tokenizer"):
        raise RuntimeError("Native source pretokenization not preserved")
    if candidate_doc.get("post_processor") is not None or candidate_doc.get("normalizer") is not None:
        raise RuntimeError("Unexpected source special postprocess/normalizer retained")
    originals=source_doc["model"]["merges"]
    def pair(m):return tuple(m.split(" ",1)) if isinstance(m,str) else tuple(m)
    orig_index={pair(m):i for i,m in enumerate(originals)}
    source_order=[]
    seen=set(g.BYTE_INVERSE)
    for m in candidate_doc["model"]["merges"]:
        a,b=pair(m)
        if (a,b) not in orig_index:
            raise RuntimeError("Original source merge not retained exactly")
        rank=orig_index[(a,b)]
        source_order.append(rank)
        if a not in seen or b not in seen or (a+b) in seen:
            raise RuntimeError("Merge graph not original-rank-reachable/topological")
        seen.add(a+b)
    if source_order!=sorted(source_order):
        raise RuntimeError("Original teacher merge rank order changed")
    if seen != set(candidate_doc["model"]["vocab"])-{"<|endoftext|>","<|pad|>"}:
        raise RuntimeError("Candidate vocabulary not exactly the retained dependency graph")
    return {"max_raw_piece_bytes":max(map(len,raw)),
            "source_merge_subset":True,"native_pretokenizer_exact":True,
            "learned_ascii_merges":len(candidate_doc["model"]["merges"])}
def main():
    p=argparse.ArgumentParser()
    for arg in ("source","baseline","candidate","design","aggregate","prereg"):
        p.add_argument("--"+arg,type=Path,required=True)
    args=p.parse_args()
    if (g.sha256_file(args.design)!=PIN_DESIGN or
        g.sha256_file(args.prereg)!=PIN_PREREG):
        raise RuntimeError("Original role or preregistration SHA drift")
    teacher,orig_doc=load("source",args.source,PIN_SOURCE)
    old,_=load("selected",args.baseline,PIN_BASE)
    receipt=json.loads(args.aggregate.read_text(encoding="utf-8"))
    if (receipt.get("schema")!="t64-mellum-native-merge-subset-design-challenger-v1" or
        receipt.get("chosen_candidate_tokenizer_SHA256")!=g.sha256_file(args.candidate) or
        receipt.get("source_model_weights_modified",False) or
        receipt.get("actual_teacher_logits_used") is not False or
        receipt.get("student_model_weights_trained") is not False or
        receipt.get("fresh_lockbox_confirmation") is not False):
        raise RuntimeError("Not research-only original challenger receipt")
    candidate=Tokenizer.from_file(str(args.candidate))
    geom=validate_candidate(json.loads(args.candidate.read_text(encoding="utf-8")),orig_doc)
    n=Counter()
    for line in args.design.open("r",encoding="utf-8"):
        row=json.loads(line)
        if row.get("source_role")!="research_only_tokenizer" or not row["text"].isascii():
            raise RuntimeError("Source role violated")
        family=row["source_group_hash"]
        if int(hashlib.sha256(family.encode("utf-8")).hexdigest()[:16],16)%10!=0:
            continue
        text=row["text"]
        te=toks(teacher,text);ba=toks(old,text);ch=toks(candidate,text)
        ends=endpoints(te)
        n["docs"]+=1
        n["teacher_tokens"]+=len(te)
        n["baseline_tokens"]+=len(ba)
        n["candidate_tokens"]+=len(ch)
        n["candidate_aligned"]+=len(ends&endpoints(ch))
        n["baseline_aligned"]+=len(ends&endpoints(ba))
        n["candidate_fewer_teacher_docs"]+=int(len(ch)<len(te))
    if n["docs"]!=2331:raise RuntimeError("Tuning group size changed")
    selected=receipt["chosen_profile"]
    if selected not in PROFILES or set(receipt["profile_results"])!=set(PROFILES):
        raise RuntimeError("Source profile set changed")
    scores=receipt["profile_results"][selected]["scores"]
    compare={
        "docs":"docs",
        "teacher_tokens":"teacher_tokens",
        "baseline_tokens":"baseline_tokens",
        "candidate_tokens":"new_tokens",
        "candidate_aligned":"new_aligned",
        "baseline_aligned":"baseline_aligned",
        "candidate_fewer_teacher_docs":"student_fewer_teacher_docs"}
    for ours,theirs in compare.items():
        if n[ours]!=scores[theirs]:
            raise RuntimeError("Independent tuning metric differs: "+ours)
    # Independently check maximizer among three frozen profiles.
    selection=lambda key: (receipt["profile_results"][key]["scores"]["selection_score"],
       receipt["profile_results"][key]["scores"]["C_s"],
       -receipt["profile_results"][key]["scores"]["new_tokens"],-PROFILES.index(key))
    if selected!=max(PROFILES,key=selection):
        raise RuntimeError("Recorded winner not same preregistered score maximizer")
    cs=n["candidate_aligned"]/n["candidate_tokens"]
    basecs=n["baseline_aligned"]/n["baseline_tokens"]
    if abs(cs-scores["C_s"])>1e-12 or abs(basecs-scores["baseline_C_s"])>1e-12:
        raise RuntimeError("Unmatched source-geometry measure")
    print("INDEPENDENT_NATIVE_MERGE_CHALLENGER_OK",json.dumps({
        "winner":selected,"docs":n["docs"],
        "Cs":cs,"base_Cs":basecs,"delta_pp":(cs-basecs)*100,
        "candidate_to_reference_tokens":n["candidate_tokens"]/n["baseline_tokens"],
        "student_fewer_teacher_docs":n["candidate_fewer_teacher_docs"],
        "candidate_sha256":g.sha256_file(args.candidate),
        "aggregate_sha256":g.sha256_file(args.aggregate),
        "source_candidate_always_original_merge":True,
        **geom},sort_keys=True))
if __name__=="__main__":main()
