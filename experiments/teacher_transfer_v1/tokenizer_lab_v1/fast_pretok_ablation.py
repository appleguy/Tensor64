#!/usr/bin/env python3
"""One-shot fast pretokenizer ablation on existing untrained Mellum native max16.

Original BPE vocab, native teacher merges, EOS/PAD and decoder remain unchanged.
Only changes student pretokenizer. Native WRX CPU, no student model training.
"""
from __future__ import annotations
import argparse,hashlib,json,os,random,statistics,time
from collections import Counter
from pathlib import Path
from tokenizers import Tokenizer,pre_tokenizers
import geometry

PIN={
 "design":"4427edf42ad1e442d546f25c787ad424ecfe4e9450dae126f5006f53170f9f26",
 "source":"58548a346eb073e5132bf7d8ad17dc6971bca36ade378ca4d2bfbc49bf60da2a",
 "baseline":"898ef18e1244be519b6e270239e342189ebd0cc30756da4e0fef6a1968068490",
 "prereg":"73723b67c1e7632b7d327e2d91d9b10f6642765237252b18dff03dc26c3c23cf"}
def sha(path):return geometry.sha256_file(path)
def raw_parts(tokenizer,text):
    enc=tokenizer.encode(text,add_special_tokens=False)
    p=[bytes(geometry.BYTE_INVERSE[ch] for ch in glyph) for glyph in enc.tokens]
    if b"".join(p)!=text.encode("ascii"):
        raise ValueError("Original/student full-text byte reconstruction invalid")
    return p
def endings(pieces):
    x=0;points=set()
    for p in pieces:
        x+=len(p);points.add(x)
    return points
def main():
    p=argparse.ArgumentParser()
    for name in ("source","design","baseline","prereg","output"):
        p.add_argument("--"+name,type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError("Research artifact is write-once")
    for k,pin in PIN.items():
        if sha(getattr(args,k))!=pin:
            raise ValueError("Source/prereg/inference-free prototype changed: "+k)
    original_doc=json.loads(args.baseline.read_text(encoding="utf-8"))
    native=Tokenizer.from_file(str(args.baseline))
    fast=Tokenizer.from_file(str(args.baseline))
    fast.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False,use_regex=False)
    proposed=json.loads(fast.to_str())
    prior=geometry.student_raw_pieces(original_doc)
    after=geometry.student_raw_pieces(proposed)
    if (prior!=after or original_doc["model"]!=proposed["model"] or
        original_doc["decoder"]!=proposed["decoder"] or
        original_doc["added_tokens"]!=proposed["added_tokens"] or
        original_doc.get("normalizer")!=proposed.get("normalizer") or
        original_doc.get("post_processor")!=proposed.get("post_processor")):
        raise ValueError("Change was not ONLY original student pretokenizer")
    if proposed["pre_tokenizer"]["type"]!="ByteLevel" or proposed["pre_tokenizer"]["use_regex"] is not False:
        raise ValueError("Fast pretokenizer not actually selected")
    if max(map(len,after))>16 or len(after)!=16382:
        raise ValueError("Original 16K source merge byte length or count changed")
    for text in ("東京 👍 å", "A\x00B", "😀", " ABC 123\n", "x y 2.5", "é e\u0301"):
        if fast.decode(fast.encode(text,add_special_tokens=False).ids,skip_special_tokens=False)!=text:
            raise ValueError("UTF-8 byte fallback broken")
    teacher=Tokenizer.from_file(str(args.source))
    texts=[]
    for raw in args.design.open("r",encoding="utf-8"):
        row=json.loads(raw)
        if row.get("source_role")!="research_only_tokenizer" or not row["text"].isascii():
            raise ValueError("Source role or ASCII test invalid")
        if int(hashlib.sha256(row["source_group_hash"].encode()).hexdigest()[:16],16)%10==0:
            texts.append(row["text"])
    if len(texts)!=2331:raise ValueError("Original groupblocking split changed")
    old_counts=Counter()
    for text in texts:
        tp=raw_parts(teacher,text)
        a=raw_parts(native,text)
        b=raw_parts(fast,text)
        tr=endings(tp)
        old_counts["docs"]+=1
        old_counts["bytes"]+=len(text)
        old_counts["source_tokens"]+=len(tp)
        old_counts["native_student_tokens"]+=len(a)
        old_counts["fast_student_tokens"]+=len(b)
        old_counts["native_C_s_hits"]+=len(endings(a)&tr)
        old_counts["fast_C_s_hits"]+=len(endings(b)&tr)
        old_counts["native_shorter_teacher_docs"]+=int(len(a)<len(tp))
        old_counts["fast_shorter_teacher_docs"]+=int(len(b)<len(tp))
    native_Cs=old_counts["native_C_s_hits"]/old_counts["native_student_tokens"]
    fast_Cs=old_counts["fast_C_s_hits"]/old_counts["fast_student_tokens"]
    ratio=old_counts["fast_student_tokens"]/old_counts["native_student_tokens"]-1
    # A consistent CPU binding-based profile, not physical N64 throughput.
    byname={"native":native,"no_regex":fast}
    timings={name:[] for name in byname}
    for name in ("native","no_regex"):
        for _ in range(2):byname[name].encode_batch(texts,add_special_tokens=False)
    for step in range(7):
        order=list(byname)
        random.Random(20261102+step).shuffle(order)
        for name in order:
            t0=time.perf_counter()
            encoded=byname[name].encode_batch(texts,add_special_tokens=False)
            dt=time.perf_counter()-t0
            if not encoded or dt<=0:
                raise ValueError("Empty host encode profile")
            timings[name].append(dt)
    host={k:{"seconds_7_runs":[round(x,5) for x in v],
        "median_seconds":statistics.median(v),
        "median_MiB_per_second":old_counts["bytes"]/(1<<20)/statistics.median(v)}
          for k,v in timings.items()}
    speed=host["no_regex"]["median_MiB_per_second"]/host["native"]["median_MiB_per_second"]
    gate_cs=fast_Cs>=native_Cs-0.0025
    gate_tokens=ratio<=0.01
    gate_speed=speed>=1.2
    gate=gate_cs and gate_tokens and gate_speed
    report={
        "schema":"t64-mellum-original-native-merge-fast-pretokenizer-ablation-v1",
        "predeclared_prereg_sha256":PIN["prereg"],
        "original_student_native_max16_sha256":PIN["baseline"],
        "student_vocab_ID_byte_mapping_unchanged":True,
        "source_native_merge_graph_unchanged":True,
        "experimental_student_pretokenizer":"ByteLevel(add_prefix_space=False,use_regex=False)",
        "student_ordinary_max_raw_bytes":max(map(len,after)),
        "student_ordinary_IDs":len(after),
        "source_groupblocked_design_tune":dict(old_counts),
        "native_C_s":native_Cs,"fast_C_s":fast_Cs,
        "fast_minus_native_boundary_alignment_pp":100*(fast_Cs-native_Cs),
        "fast_vs_native_extra_student_tokens_pct":100*ratio,
        "host_cpu_profile":host,
        "fast_over_native_host_speed_ratio":speed,
        "predeclared_gate_parts":{"Cs":gate_cs,"tokens":gate_tokens,"speed":gate_speed},
        "predeclared_all_gates_passed":gate,
        "student_embeddings_or_output_heads_trained":False,
        "GPU_used":False,"teacher_model_logits_used":False,
        "not_physical_N64_timing":True,
        "frozen_source_reused_not_new_lockbox":True}
    mask=os.umask(0o077)
    try:args.output.mkdir(parents=True,mode=0o700,exist_ok=False)
    finally:os.umask(mask)
    new_path=args.output/"Mellum2_NATIVE_MERGE_MAX16_FAST_PRETOK_UNTRAINED.tokenizer.json"
    new_path.write_text(json.dumps(proposed,indent=2,sort_keys=True,ensure_ascii=False)+"\n",encoding="utf-8")
    if Tokenizer.from_file(str(new_path)).get_vocab_size(with_added_tokens=True)!=16384:
        raise ValueError("New full student serialization has changed vocabulary size")
    report["fast_pretokenizer_student_sha256"]=sha(new_path)
    report_path=args.output/"AGGREGATE.json"
    report_path.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print("MELLUM_FAST_PRETOKENIZER_ABLATION_OK",json.dumps({
        "candidate_sha256":report["fast_pretokenizer_student_sha256"],
        "aggregate_sha256":sha(report_path),
        "fast_minus_native_Cs_pp":report["fast_minus_native_boundary_alignment_pp"],
        "extra_student_tokens_pct":report["fast_vs_native_extra_student_tokens_pct"],
        "host_speed_ratio":speed,
        "gate":gate},sort_keys=True))
if __name__=="__main__":main()
