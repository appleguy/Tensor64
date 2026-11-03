#!/usr/bin/env python3
"""SCO-396 source-pinned TRAIN selection for matched real Mellum CE/KD.

Deterministic and private: selects four dialogues exclusively from previously
admitted original TRAIN source families and four INNER_DEV from a different
TRAIN-origin family. Never draws from public tokenizer diagnostics or C1
scoring-only / locked evaluation. Output texts never leave the private WRX F:.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import gpu2_mellum_ce_canary as prior

def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(8<<20),b""):h.update(b)
    return h.hexdigest()

def write_once(path,doc):
    with path.open("x",encoding="utf-8") as f:
        json.dump(doc,f,sort_keys=True,indent=2,ensure_ascii=False)
        f.write("\n")

def run(args):
    if args.out_dir.exists():
        raise FileExistsError("Selected source output must be write-once")
    train,dev,older=prior.prepare(args.source,args.student,16,12)
    original={r["digest"]:r for r in train+dev}
    recovered={}
    for line in args.source.open("r",encoding="utf-8"):
        row=json.loads(line)
        msgs=row.get("messages",[])
        if len(msgs)<2 or not isinstance(msgs[0],dict) or not isinstance(msgs[1],dict):
            continue
        u=msgs[0].get("content")
        a=msgs[1].get("content")
        if not isinstance(u,str) or not isinstance(a,str):
            continue
        dig=hashlib.sha256((u+"\0"+a).encode("utf-8")).hexdigest()
        if dig not in original or dig in recovered:
            continue
        if row.get("source")!=original[dig]["source"]:
            raise ValueError("Original TRAIN source family drift")
        recovered[dig]={"source":row["source"],"digest":dig,"user":u,
                        "answer":a,"user_sha256":hashlib.sha256(u.encode("utf-8")).hexdigest(),
                        "answer_sha256":hashlib.sha256(a.encode("utf-8")).hexdigest(),
                        "answer_utf8_bytes":len(a.encode("utf-8"))}
    if set(recovered)!=set(original):
        raise RuntimeError("Original source row recovery incomplete")
    forbid=("<|im_start|>","<|im_end|>","<|eot_id|>","<think>","</think>")
    def suitable(r):
        u,a=r["user"],r["answer"]
        return (len(u.encode("utf-8"))<=350 and
                20<=len(a.encode("utf-8"))<=250 and
                not any(x in u or x in a for x in forbid) and
                a not in u and
                a.isascii())
    samples=[]
    for src in ("smol-magpie-ultra-short","smol-contraints"):
        options=[recovered[r["digest"]] for r in train
                 if r["source"]==src and suitable(recovered[r["digest"]])]
        if len(options)<2:
            raise RuntimeError(f"Insufficient original source family eligible {src}: {len(options)}")
        samples+=options[:2]
    devs=[recovered[r["digest"]] for r in dev
          if suitable(recovered[r["digest"]])]
    if len(devs)<4:
        raise RuntimeError(f"Insufficient source-family INNER_DEV: {len(devs)}")
    devs=devs[:4]
    if (set(x["digest"] for x in samples)&set(x["digest"] for x in devs) or
        set(x["source"] for x in samples)&set(x["source"] for x in devs)):
        raise RuntimeError("TRAIN/INNER_DEV exact source group overlap")
    for n,r in enumerate(samples):
        r["role"]="TRAIN"
        r["sample_id"]="T"+str(n)
    for n,r in enumerate(devs):
        r["role"]="INNER_DEV"
        r["sample_id"]="D"+str(n)
    args.out_dir.mkdir(parents=True,mode=0o700)
    private=args.out_dir/"SELECTED_SOURCE_ROWS_PRIVATE.json"
    write_once(private,{
        "schema":"sco396-native-mellum-source-role-selection-v1",
        "training_examples":samples,
        "inner_dev_examples":devs,
        "source_original_filtered_sft_sample_sha256":prior.SOURCE_SHA,
        "selected_student_original_sha256":prior.TOKENIZER_SHA,
        "original_source_role_receipt":older,
        "selection_method":"first two per pinned TRAIN family from deterministic prior CE train16; first four from separately named source-family inner_DEV12",
        "source_origin":"HuggingFaceTB/smol-smoltalk originally filtered TRAIN; research-only",
        "semantic_disjointness_proven":False,
        "lockbox_disjointness_proven":False,
        "independent_release_rights_certified":False,
        "teacher_score_start_role":"native user message through original model chat template",
        "student_prefix_rule":"bytes must exactly decode original model official chat prompt; role tokens ordinary bytes, NOT native student special IDs",
        "original_controls_not_relabelled":True,
        "locked_evaluation_or_C1_scoring_used":False,
    })
    receipt={
        "schema":"sco396-source-pinned-private-sft-train-innerdev-selection-v1",
        "source_input_sha256":sha(args.source),
        "source_train_sha256":prior.SOURCE_SHA,
        "selected_student_sha256":prior.TOKENIZER_SHA,
        "private_rows_sha256":sha(private),
        "train_rows":len(samples),
        "inner_dev_rows":len(devs),
        "train_source_counts":dict(Counter(x["source"] for x in samples)),
        "inner_dev_source_counts":dict(Counter(x["source"] for x in devs)),
        "train_digest_set_sha256":hashlib.sha256(
            "\n".join(sorted(x["digest"] for x in samples)).encode()).hexdigest(),
        "inner_dev_digest_set_sha256":hashlib.sha256(
            "\n".join(sorted(x["digest"] for x in devs)).encode()).hexdigest(),
        "train_raw_answer_bytes":sum(x["answer_utf8_bytes"] for x in samples),
        "inner_dev_raw_answer_bytes":sum(x["answer_utf8_bytes"] for x in devs),
        "source_family_disjoint_train_dev":True,
        "source_file_unchanged":True,
        "only_private_pinned_train_used":True,
        "semantic_disjointness_not_certified":True,
        "prepared_for_source_aligned_teacher_scoring_only":True,
    }
    write_once(args.out_dir/"SOURCE_SELECTION_AGGREGATE.json",receipt)
    print("SOURCE_PINNED_TRAIN_FOR_REAL_TEACHER_OK",json.dumps({
        "train_rows":len(samples),"dev_rows":len(devs),
        "train_counts":receipt["train_source_counts"],
        "dev_counts":receipt["inner_dev_source_counts"],
        "answer_bytes":receipt["train_raw_answer_bytes"],
        "private_sha":receipt["private_rows_sha256"],
        "aggregate_sha":sha(args.out_dir/"SOURCE_SELECTION_AGGREGATE.json"),
    },sort_keys=True))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--student",type=Path,required=True)
    p.add_argument("--out-dir",type=Path,required=True)
    run(p.parse_args())
if __name__=="__main__":main()
