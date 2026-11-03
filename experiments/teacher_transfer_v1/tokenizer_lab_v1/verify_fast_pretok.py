#!/usr/bin/env python3
"""Independent native Windows CPU source-only tokenizer pretokenizer ablation audit."""
from __future__ import annotations
import argparse,hashlib,json
from collections import Counter
from pathlib import Path
from tokenizers import Tokenizer
import geometry as g

def raw_text_tokens(model,text):
    enc=model.encode(text,add_special_tokens=False)
    raw=[bytes(g.BYTE_INVERSE[ch] for ch in glyph) for glyph in enc.tokens]
    if b"".join(raw)!=text.encode("ascii"):
        raise ValueError("Original source / student bytes changed")
    return raw
def ends(parts):
    curr=0;out=set()
    for raw in parts:
        curr+=len(raw);out.add(curr)
    return out
def main():
    p=argparse.ArgumentParser()
    for key in ("source","baseline","candidate","design","aggregate","prereg"):
        p.add_argument("--"+key,type=Path,required=True)
    args=p.parse_args()
    pins={
      "source":"58548a346eb073e5132bf7d8ad17dc6971bca36ade378ca4d2bfbc49bf60da2a",
      "baseline":"898ef18e1244be519b6e270239e342189ebd0cc30756da4e0fef6a1968068490",
      "design":"4427edf42ad1e442d546f25c787ad424ecfe4e9450dae126f5006f53170f9f26",
      "prereg":"73723b67c1e7632b7d327e2d91d9b10f6642765237252b18dff03dc26c3c23cf"}
    for k,expected in pins.items():
        if g.sha256_file(getattr(args,k))!=expected:
            raise ValueError("Immutable source/prereg pin mismatch: "+k)
    receipt=json.loads(args.aggregate.read_text(encoding="utf-8"))
    if receipt.get("fast_pretokenizer_student_sha256")!=g.sha256_file(args.candidate) or receipt.get("GPU_used") is not False or receipt.get("student_embeddings_or_output_heads_trained") is not False:
        raise ValueError("Reported new student artifact does not match source role")
    original=json.loads(args.baseline.read_text(encoding="utf-8"))
    cand=json.loads(args.candidate.read_text(encoding="utf-8"))
    if any(cand.get(k)!=original.get(k) for k in ("model","decoder","added_tokens","normalizer","post_processor")):
        raise ValueError("Unexpected model/vocab/decoder change")
    if cand["pre_tokenizer"]["type"]!="ByteLevel" or cand["pre_tokenizer"]["use_regex"] is not False:
        raise ValueError("Not the preregistered fast pretokenizer")
    raw=g.student_raw_pieces(cand)
    if len(raw)!=16382 or max(map(len,raw))>16:
        raise ValueError("Original ASCII16K source merge contract violated")
    teacher=Tokenizer.from_file(str(args.source))
    old=Tokenizer.from_file(str(args.baseline))
    new=Tokenizer.from_file(str(args.candidate))
    counter=Counter()
    for line in args.design.open("r",encoding="utf-8"):
        row=json.loads(line)
        if row["source_role"]!="research_only_tokenizer" or not row["text"].isascii():
            raise ValueError("Research role changed")
        if int(hashlib.sha256(row["source_group_hash"].encode()).hexdigest()[:16],16)%10:
            continue
        t=row["text"]
        teacher_p=raw_text_tokens(teacher,t)
        old_p=raw_text_tokens(old,t)
        new_p=raw_text_tokens(new,t)
        teacher_bound=ends(teacher_p)
        counter["docs"]+=1
        counter["source_tokens"]+=len(teacher_p)
        counter["native_student_tokens"]+=len(old_p)
        counter["fast_student_tokens"]+=len(new_p)
        counter["native_C_s_hits"]+=len(teacher_bound&ends(old_p))
        counter["fast_C_s_hits"]+=len(teacher_bound&ends(new_p))
        counter["native_shorter_teacher_docs"]+=int(len(old_p)<len(teacher_p))
        counter["fast_shorter_teacher_docs"]+=int(len(new_p)<len(teacher_p))
    if counter["docs"]!=2331 or any(counter[k]!=receipt["source_groupblocked_design_tune"][k] for k in counter):
        raise ValueError("Independent original-native token boundary counts disagree")
    cs=counter["fast_C_s_hits"]/counter["fast_student_tokens"]
    oldcs=counter["native_C_s_hits"]/counter["native_student_tokens"]
    inflation=counter["fast_student_tokens"]/counter["native_student_tokens"]-1
    gates=cs>=oldcs-.0025 and inflation<=.01
    if gates!=(receipt["predeclared_gate_parts"]["Cs"] and receipt["predeclared_gate_parts"]["tokens"]):
        raise ValueError("Declared source structural gate not repeatable")
    for s in ("CJK 中文 test","Hello,\n world!","A\x00B","🎮"):
        if new.decode(new.encode(s,add_special_tokens=False).ids,skip_special_tokens=False)!=s:
            raise ValueError("New tokenizer Unicode fallback broken")
    print("INDEPENDENT_FAST_PRETOKENIZER_AUDIT_OK",json.dumps({
      "candidate_sha256":g.sha256_file(args.candidate),
      "aggregate_sha256":g.sha256_file(args.aggregate),
      "max_raw_bytes":max(map(len,raw)),
      "source_docs":counter["docs"],
      "Cs":cs,"native_Cs":oldcs,
      "token_ratio":1+inflation,
      "structural_gates":gates,
      "host_speed_measured_independently":False,
      "original_vocab_ID_byte_and_merge_graph_unchanged":True,
      "new_student_weights_trained":False},sort_keys=True))
if __name__=="__main__":main()
