#!/usr/bin/env python3
"""Independent, one-shot source-merge hybrid verifier on original WRX CPU.

Uses the original model, prior candidate and pinned design source. Does not
invoke optimizer, frequency aggregation, token subset construction or
production scoring implementation. Never outputs per-source example or token.
"""
from __future__ import annotations
import argparse,hashlib,json
from collections import Counter
from pathlib import Path
from tokenizers import Tokenizer
import geometry as g

PINS={
    "source":"58548a346eb073e5132bf7d8ad17dc6971bca36ade378ca4d2bfbc49bf60da2a",
    "baseline":"cd8250ba09636b61cfd6a235a1eba55093bf717bc7c400a9dfe4c4c68d875582",
    "uncapped":"6e89bdf726ef7582a728ed9df938c29533f26b0ba62bb74c9cf8cf3c2b46c5a7",
    "design":"4427edf42ad1e442d546f25c787ad424ecfe4e9450dae126f5006f53170f9f26",
    "prereg":"2251e5742bee7daa31a0db236eafc8374161618e497bfaa3011aa8b8513209af"}
def pair(row):
    return tuple(row.split(" ",1)) if isinstance(row,str) else tuple(row)
def raw(token):
    return bytes(g.BYTE_INVERSE[x] for x in token)
def check_child(source,child):
    vocab=child["model"]["vocab"]
    if len(vocab)!=16384 or set(vocab.values())!=set(range(16384)):
        raise ValueError("Original source child not exact 16,384 contiguous IDs")
    if vocab.get("<|endoftext|>")!=0 or vocab.get("<|pad|>")!=1:
        raise ValueError("EOS/PAD policy lost")
    if child["pre_tokenizer"]!=source["pre_tokenizer"] or child.get("normalizer") is not None or child.get("post_processor") is not None:
        raise ValueError("Native pretokenizer/source normalization changed")
    if len(child["model"]["merges"])!=16126:
        raise ValueError("Wrong learned source merges")
    all_source={pair(x):i for i,x in enumerate(source["model"]["merges"])}
    ranks=[]
    base=set(g.BYTE_INVERSE)
    reachable=set(base)
    for item in child["model"]["merges"]:
        components=pair(item)
        if components not in all_source:
            raise ValueError("Non-original teacher merge inserted")
        ranks.append(all_source[components])
        a,b=components
        if a not in reachable or b not in reachable or a+b in reachable:
            raise ValueError("Unreachable/duplicate source merge ancestor")
        if len(raw(a+b))>16 or any(c>=128 for c in raw(a+b)):
            raise ValueError("Long/nonASCII learned piece survived 16 cap")
        reachable.add(a+b)
    if ranks!=sorted(ranks) or len(reachable)!=16382 or reachable!=set(vocab)-{"<|endoftext|>","<|pad|>"}:
        raise ValueError("Original BPE rank/subset/byte-reachability invalid")
    pieces={raw(tok):i for tok,i in vocab.items() if i>1}
    if len(pieces)!=16382 or len({x for x in pieces if len(x)==1})!=256:
        raise ValueError("Missing all 256 byte-base tokens")
    return pieces
def endpoints(pieces):
    total=0;out=set()
    for p in pieces:
        total+=len(p);out.add(total)
    return out
def tokenize(tokenizer,text):
    enc=tokenizer.encode(text,add_special_tokens=False)
    bs=[raw(p) for p in enc.tokens]
    if b"".join(bs)!=text.encode("ascii"):
        raise ValueError("Tokenizer source byte reconstruction changed")
    return bs
def main():
    ap=argparse.ArgumentParser()
    for name in (*PINS,"candidate","aggregate"):
        ap.add_argument("--"+name,type=Path,required=True)
    args=ap.parse_args()
    for name,pin in PINS.items():
        if g.sha256_file(getattr(args,name))!=pin:
            raise ValueError("Original source pin changed: "+name)
    result=json.loads(args.aggregate.read_text(encoding="utf-8"))
    if (result.get("schema")!="t64-mellum-native-merge-frequency-cap16-research-v1"
       or result.get("candidate_student_sha256")!=g.sha256_file(args.candidate)
       or result.get("student_embeddings_output_heads_trained") is not False
       or result.get("GPU_used") is not False):
        raise ValueError("Research-only selected hybrid identity mismatch")
    source_doc=json.loads(args.source.read_text(encoding="utf-8"))
    child_doc=json.loads(args.candidate.read_text(encoding="utf-8"))
    pieces=check_child(source_doc,child_doc)
    teacher=Tokenizer.from_file(str(args.source))
    baseline=Tokenizer.from_file(str(args.baseline))
    uncapped=Tokenizer.from_file(str(args.uncapped))
    candidate=Tokenizer.from_file(str(args.candidate))
    for text in ("é 東京 😊", "A\x00B", "\n   ABC 123", "mail@example.com", "🙂"):
        if candidate.decode(candidate.encode(text,add_special_tokens=False).ids,skip_special_tokens=False)!=text:
            raise ValueError("UTF8 byte fallback changed")
    score=Counter()
    for line in args.design.open("r",encoding="utf-8"):
        obj=json.loads(line)
        if obj.get("source_role")!="research_only_tokenizer" or not obj["text"].isascii():
            raise ValueError("Private tokenizer research roles changed")
        group=obj["source_group_hash"]
        if int(hashlib.sha256(group.encode()).hexdigest()[:16],16)%10:
            continue
        txt=obj["text"]
        a=tokenize(teacher,txt)
        b=tokenize(uncapped,txt)
        c=tokenize(candidate,txt)
        d=tokenize(baseline,txt)
        te=endpoints(a)
        score["docs"]+=1
        for name,p in (("teacher",a),("uncapped",b),("capped",c),("V2",d)):
            score[name+"_tokens"]+=len(p)
            if name!="teacher":score[name+"_aligned"]+=len(te&endpoints(p))
        score["capped_fewer_than_teacher_docs"]+=int(len(c)<len(a))
        score["uncapped_fewer_than_teacher_docs"]+=int(len(b)<len(a))
    recorded=result["design_tune_metrics"]
    if score["docs"]!=2331:
        raise ValueError("Groupblocked original tune count changed")
    for key in ("docs","teacher_tokens","uncapped_tokens","capped_tokens",
                "capped_fewer_than_teacher_docs","uncapped_fewer_than_teacher_docs"):
        if score[key]!=recorded[key]:
            raise ValueError("Independent native source count mismatch: "+key)
    for key,key2 in (("uncapped_aligned","teacher_aligned_uncapped"),
                     ("capped_aligned","teacher_aligned_capped"),
                     ("V2_aligned","teacher_aligned_original")):
        if score[key]!=recorded[key2]:
            raise ValueError("Independent source native boundary count mismatch "+key)
    # Separate prefix-match dictionary oracle, not the producer's trie.
    native=source_doc["model"]["vocab"]
    ordinary_controls={int(x["id"]) for x in source_doc.get("added_tokens",[]) if x.get("special")}|{0,28}
    incoming=set()
    residual=0
    longest=max(map(len,pieces))
    for surface,idx in native.items():
        if idx in ordinary_controls:
            residual+=1
            continue
        try:
            r=raw(surface)
        except KeyError:
            residual+=1
            continue
        hits=[pieces[r[:n]] for n in range(1,min(longest,len(r))+1) if r[:n] in pieces]
        if hits:incoming.add(hits[-1])
        else:residual+=1
    if len(native)!=98304 or residual!=result["firsthop_original_native_full_head"]["native_residual_class_count"] or 16382-len(incoming)!=result["firsthop_original_native_full_head"]["ordinary_student_ids_without_firsthop"]:
        raise ValueError("Independent full teacher vocab coverage disagrees")
    counts=score
    cs=score["capped_aligned"]/score["capped_tokens"]
    cu=score["uncapped_aligned"]/score["uncapped_tokens"]
    inflation=score["capped_tokens"]/score["uncapped_tokens"]-1
    gate=cs>=cu-0.0015 and inflation<=0.01 and 16382-len(incoming)==0 and max(map(len,pieces))<=16 and score["capped_fewer_than_teacher_docs"]<=score["uncapped_fewer_than_teacher_docs"]
    if abs(cs-recorded["capped_C_s"])>1e-13 or abs(cu-recorded["uncapped_C_s"])>1e-13 or gate!=result["preregistered_research_gate_pass"]:
        raise ValueError("Hybrid preregistered gate or metric changed")
    print("INDEPENDENT_MELLUM_NATIVE_MAX16_OK",json.dumps({
        "candidate_sha256":g.sha256_file(args.candidate),
        "private_aggregate_sha256":g.sha256_file(args.aggregate),
        "research_gate":gate,"max_student_raw_bytes":max(map(len,pieces)),
        "tune_docs":score["docs"],"new_Cs":cs,"uncapped_Cs":cu,
        "alignment_delta_pp":100*(cs-cu),"token_inflation_pct":100*inflation,
        "zero_firsthop":16382-len(incoming),
        "native_source_residual_classes":residual,
        "student_heads_trained":False},sort_keys=True))
if __name__=="__main__":main()
