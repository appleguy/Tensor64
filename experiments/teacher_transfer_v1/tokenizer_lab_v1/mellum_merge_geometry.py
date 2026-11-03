#!/usr/bin/env python3
"""Compare complete original-native first-hop coverage for two private Mellum BPEs.

Structural byte only; original source controls go into explicit residual.
"""
from __future__ import annotations
import argparse,json
from collections import Counter
from pathlib import Path
import geometry as g
SOURCE_SHA="58548a346eb073e5132bf7d8ad17dc6971bca36ade378ca4d2bfbc49bf60da2a"
BASE_SHA="cd8250ba09636b61cfd6a235a1eba55093bf717bc7c400a9dfe4c4c68d875582"
ALT_SHA="6e89bdf726ef7582a728ed9df938c29533f26b0ba62bb74c9cf8cf3c2b46c5a7"
WIDTH=98304
def score(doc,student):
    source=json.loads(doc.read_text(encoding="utf-8"))
    student_map=g.student_raw_pieces(json.loads(student.read_text(encoding="utf-8")))
    trie=g.trie_from_raw(student_map)
    controls={0,28}
    seen=set()
    incoming=Counter()
    residual=0
    for i,piece in g.hf_native_ordinary({"source_kind":"hf_bytelevel_bpe","controls":sorted(controls)},source):
        if i in seen:raise ValueError("Native source output duplicate")
        seen.add(i)
        if piece is None:
            residual+=1
            continue
        chosen,_=g.longest_prefix(trie,piece)
        if chosen is None:
            residual+=1
        else:
            if chosen in (0,1) or chosen>=16384:
                raise ValueError("Invalid special student native assignment")
            incoming[chosen]+=1
    if len(seen)!=WIDTH or any(x not in seen for x in range(WIDTH)):
        raise ValueError("Full source output head not audited")
    return {
        "native_classes":WIDTH,
        "native_residual_classes":residual,
        "student_no_onehop_ids":sum(incoming.get(i,0)==0 for i in range(2,16384)),
        "student_onehop_incoming_ids":len(incoming),
        "students_total_ordinary":16382,
        "native_student_EOS_PAD_unqualified":True,
        "no_real_logits_or_model":True,
    }
def main():
    p=argparse.ArgumentParser()
    for name in ("source","baseline","candidate","output"):
        p.add_argument("--"+name,type=Path,required=True)
    args=p.parse_args()
    if args.output.exists():raise FileExistsError("Write-once output exists")
    if (g.sha256_file(args.source)!=SOURCE_SHA or
        g.sha256_file(args.baseline)!=BASE_SHA or
        g.sha256_file(args.candidate)!=ALT_SHA):
        raise ValueError("Source/student SHA pins drift")
    results={"baseline":score(args.source,args.baseline),
             "candidate":score(args.source,args.candidate)}
    report={"schema":"t64-mellum-merged-ASCII16K-native-firsthop-comparison-v1",
        "original_native_sha256":SOURCE_SHA,
        "baseline_student_sha256":BASE_SHA,
        "candidate_student_sha256":ALT_SHA,
        "conditional_teacher_likelihood_exact":False,
        "model_inference_used":False,
        "student_weights_trained":False,
        "source_roles":"ORIGINAL_TOKENIZER_STRUCTURE_ONLY",
        "result":results}
    args.output.write_text(json.dumps(report,indent=2,sort_keys=True)+"\n",encoding="utf-8")
    print("MELLUM_MERGE_GEOMETRY_OK",json.dumps({
        "baseline_zero":results["baseline"]["student_no_onehop_ids"],
        "candidate_zero":results["candidate"]["student_no_onehop_ids"],
        "baseline_residual":results["baseline"]["native_residual_classes"],
        "candidate_residual":results["candidate"]["native_residual_classes"],
        "sha256":g.sha256_file(args.output)},sort_keys=True))
if __name__=="__main__":main()
