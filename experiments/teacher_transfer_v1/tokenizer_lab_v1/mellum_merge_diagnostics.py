#!/usr/bin/env python3
"""Post-selection, previously exposed source diagnostics for Mellum2 merge v1.

NO vocab selection / training / model inference from these panels. Intended
only to measure generalization of already-selected native-merge challenger.
"""
from __future__ import annotations
import argparse,hashlib,json
from pathlib import Path
from collections import Counter
from tokenizers import Tokenizer
import geometry as g

SOURCE_PIN="58548a346eb073e5132bf7d8ad17dc6971bca36ade378ca4d2bfbc49bf60da2a"
BASE_PIN="cd8250ba09636b61cfd6a235a1eba55093bf717bc7c400a9dfe4c4c68d875582"
CHALLENGER_PIN="6e89bdf726ef7582a728ed9df938c29533f26b0ba62bb74c9cf8cf3c2b46c5a7"
DATA={
 "webdomain_diagnostic":("25e58e3c92b94640917f9b3a0260dee46a1d1a1e090523171b27f328c6df0b41",1670),
 "wikipedia_diagnostic":("b9031e1a516669604fccbef4479d491b55b4bdb13f1eff8480898d8d0f2ee377",2500)
}
def pieces(tokenizer,text):
    enc=tokenizer.encode(text,add_special_tokens=False)
    result=[bytes(g.BYTE_INVERSE[c] for c in p) for p in enc.tokens]
    if b"".join(result)!=text.encode("ascii"):
        raise ValueError("Source/native/student raw byte reconstruction failed")
    return result
def endpoints(raw):
    n=0;out=set()
    for piece in raw:
        n+=len(piece);out.add(n)
    return out
def measure(original,baseline,alternative,src):
    counts=Counter()
    for line in src.read_text(encoding="utf-8").splitlines():
        if not line.strip():continue
        row=json.loads(line)
        if row.get("source_role")!="research_only_tokenizer" or not row.get("text","").isascii():
            raise ValueError("Reused source diagnostic role or ASCII changed")
        if row.get("diagnostic_split")!=src.stem:
            raise ValueError("Source diagnostic tag changed")
        t=row["text"]
        teacher=pieces(original,t)
        base=pieces(baseline,t)
        cand=pieces(alternative,t)
        end=endpoints(teacher)
        counts["docs"]+=1
        counts["source_bytes"]+=len(t)
        counts["teacher_tokens"]+=len(teacher)
        counts["baseline_tokens"]+=len(base)
        counts["candidate_tokens"]+=len(cand)
        counts["teacher_aligned_baseline"]+=len(end&endpoints(base))
        counts["teacher_aligned_candidate"]+=len(end&endpoints(cand))
        counts["candidate_fewer_teacher_docs"]+=int(len(cand)<len(teacher))
        counts["baseline_fewer_teacher_docs"]+=int(len(base)<len(teacher))
    return {**dict(counts),
            "baseline_C_s":counts["teacher_aligned_baseline"]/counts["baseline_tokens"],
            "candidate_C_s":counts["teacher_aligned_candidate"]/counts["candidate_tokens"],
            "candidate_minus_baseline_C_s_pp":100*(
                counts["teacher_aligned_candidate"]/counts["candidate_tokens"]-
                counts["teacher_aligned_baseline"]/counts["baseline_tokens"]),
            "candidate_token_inflation_pct":100*(counts["candidate_tokens"]/counts["baseline_tokens"]-1),
            "candidate_student_to_teacher_token_ratio":counts["candidate_tokens"]/counts["teacher_tokens"]}
def main():
    p=argparse.ArgumentParser()
    for name in ("source","baseline","candidate","diagnostics_dir","output"):
        p.add_argument("--"+name,type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError("Write-once diagnostic receipt exists")
    for path,pin in ((args.source,SOURCE_PIN),(args.baseline,BASE_PIN),(args.candidate,CHALLENGER_PIN)):
        if g.sha256_file(path)!=pin:raise ValueError("Source/selected candidate drift")
    original=Tokenizer.from_file(str(args.source))
    baseline=Tokenizer.from_file(str(args.baseline))
    alternative=Tokenizer.from_file(str(args.candidate))
    results={}
    for split,(pin,count) in DATA.items():
        src=args.diagnostics_dir/(split+".jsonl")
        if g.sha256_file(src)!=pin:raise ValueError("Original diagnostic dataset drift")
        results[split]=measure(original,baseline,alternative,src)
        if results[split]["docs"]!=count:raise ValueError("Original diagnostic count changed")
        print("REUSED_DIAGNOSTIC",json.dumps({
            "split":split,
            "baseline_Cs":round(results[split]["baseline_C_s"],6),
            "challenger_Cs":round(results[split]["candidate_C_s"],6),
            "delta_pp":round(results[split]["candidate_minus_baseline_C_s_pp"],5),
            "inflation_pct":round(results[split]["candidate_token_inflation_pct"],5)},sort_keys=True),flush=True)
    report={"schema":"t64-mellum-native-merge-reused-source-diagnostic-v1",
            "source_model_weights_changed":False,"student_heads_trained":False,
            "source_role":"REUSED_EXPLORATORY_NOT_FRESH",
            "candidate_selection_changed_after_diagnostics":False,
            "original_native_source_sha256":SOURCE_PIN,
            "original_selected_student_sha256":BASE_PIN,
            "challenger_student_sha256":CHALLENGER_PIN,
            "results":results}
    args.output.write_text(json.dumps(report,sort_keys=True,indent=2)+"\n",encoding="utf-8")
    print("DIAGNOSTIC_RECEIPT_SHA",g.sha256_file(args.output))
if __name__=="__main__":main()
