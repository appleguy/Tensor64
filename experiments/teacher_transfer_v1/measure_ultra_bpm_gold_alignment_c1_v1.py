#!/usr/bin/env python3
"""CPU-only original-LFM full native logits vs Ultra C1 gold-token BPM audit.

Checks source-hashed C1 row request metadata against the exact T64RQ002 bytes,
then reports only aggregate next-token support and rank. This is scoring-only.
A first-hop BPM label is not asserted to be an exact multi-token likelihood.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import struct

import numpy as np
from measure_native_ultra_bpm_c1_v1 import (
    checked_file, filehash, logp_matrix, distribution, quantiles,
    BF16_SHA, Q8_SHA, MAP_SHA, MASK_SHA, ROWS, SOURCE_WIDTH, TARGET_WIDTH
)

def validated_rows(manifest_path, rows_path, request_path):
    manifest=json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("production_training_authorized") is not False:
        raise ValueError("C1 source training authorization drift")
    if (manifest.get("student_tokenizer_sha256") !=
        "b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98"):
        raise ValueError("C1 student source SHA drift")
    checked_file(rows_path,manifest["row_index_sha256"])
    checked_file(request_path,manifest["teacher_scoring_request_sha256"])
    contexts=[json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines()]
    data=request_path.read_bytes()
    if data[:8]!=b"T64RQ002":raise ValueError("wrong C1 scorer binary format")
    version,count=struct.unpack_from("<II",data,8)
    if version!=2 or count!=len(contexts) or count!=26:
        raise ValueError("request count/version mismatch")
    cursor=16;flat=[]
    for ctx in contexts:
        namelen,tokens,nrows=struct.unpack_from("<III",data,cursor)
        cursor+=12
        name=data[cursor:cursor+namelen].decode("ascii")
        cursor+=namelen+tokens*4
        if name!=ctx["sample_id"] or nrows!=len(ctx["row_receipts"]):
            raise ValueError("scoring metadata identity or row counts changed")
        for r in ctx["row_receipts"]:
            vals=struct.unpack_from("<IIiI",data,cursor)
            cursor+=16
            if vals != (r["teacher_logits_index"],r["student_position"],
                        r["source_native_gold_id"],r["student_native_gold_id"]):
                raise ValueError("gold token/position in binary differs from row receipt")
            flat.append(r)
    if cursor!=len(data) or len(flat)!=ROWS:
        raise ValueError("source scorer row coverage drift")
    return flat, filehash(rows_path), filehash(request_path)

def summarize_selected(matrix, selected_rows, mapping):
    items={"teacher_native_gold_prob":[], "student_BPM_gold_prob":[],
           "teacher_native_gold_rank":[], "student_BPM_gold_rank":[]}
    matches=0; student_top1_matches=0; direct_teacher_top1_matches=0
    for idx,row in selected_rows:
        teacher_gold=int(row["source_native_gold_id"])
        ultra_gold=int(row["student_native_gold_id"])
        if teacher_gold<0 or teacher_gold>=SOURCE_WIDTH or ultra_gold<=1 or ultra_gold>=TARGET_WIDTH:
            raise ValueError("ordinary score row contains an invalid gold token")
        p,total=distribution(matrix[idx])
        projected=np.bincount(mapping,weights=p,minlength=TARGET_WIDTH+1)
        residual=projected[-1]
        if residual>=total: raise ValueError("all logits orphaned")
        conditional=projected[:-1]/(total-residual)
        prob_native=float(p[teacher_gold]/total)
        prob_gold=float(conditional[ultra_gold])
        rank_native=int(1+np.count_nonzero(p>p[teacher_gold]))
        rank_ultra=int(1+np.count_nonzero(conditional>conditional[ultra_gold]))
        items["teacher_native_gold_prob"].append(prob_native)
        items["student_BPM_gold_prob"].append(prob_gold)
        items["teacher_native_gold_rank"].append(rank_native)
        items["student_BPM_gold_rank"].append(rank_ultra)
        matches+=int(mapping[teacher_gold]==ultra_gold)
        student_top1_matches+=int(int(np.argmax(conditional))==ultra_gold)
        direct_teacher_top1_matches+=int(int(np.argmax(p))==teacher_gold)
    gold=np.array(items["student_BPM_gold_prob"])
    ranks=np.array(items["student_BPM_gold_rank"])
    teacher_ranks=np.array(items["teacher_native_gold_rank"])
    count=len(gold)
    return {
        "n":count,
        "metrics":{k:quantiles(v) for k,v in items.items()},
        "source_gold_maps_to_exact_Ultra_gold_ID":{"count":matches,"fraction":matches/count},
        "teacher_native_top1_is_native_gold":{"count":direct_teacher_top1_matches,"fraction":direct_teacher_top1_matches/count},
        "BPM_top1_is_Ultra_gold":{"count":student_top1_matches,"fraction":student_top1_matches/count},
        "BPM_Ultra_gold_rank_le_32":{"count":int(np.sum(ranks<=32)),"fraction":float(np.mean(ranks<=32))},
        "BPM_Ultra_gold_rank_le_128":{"count":int(np.sum(ranks<=128)),"fraction":float(np.mean(ranks<=128))},
        "native_teacher_gold_rank_le_32":{"count":int(np.sum(teacher_ranks<=32)),"fraction":float(np.mean(teacher_ranks<=32))},
        "BPM_Ultra_gold_probability_below_1e-6":{"count":int(np.sum(gold<1e-6)),"fraction":float(np.mean(gold<1e-6))},
        "BPM_Ultra_gold_probability_exact_zero":{"count":int(np.sum(gold==0)),"fraction":float(np.mean(gold==0))},
    }

def main():
    ap=argparse.ArgumentParser()
    for arg in ("bf16","q8","map","eligibility-mask","scorer-manifest",
                "scorer-rows","scorer-requests","output"):
        ap.add_argument("--"+arg,type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists() or a.output.is_symlink():
        raise FileExistsError("refuse overwrite of first-hop gold audit")
    for name,expected in ((a.bf16,BF16_SHA),(a.q8,Q8_SHA),(a.map,MAP_SHA),
                          (a.eligibility_mask,MASK_SHA)):
        checked_file(name,expected)
    rows,rowsha,reqsha=validated_rows(
        a.scorer_manifest,a.scorer_rows,a.scorer_requests)
    mask=np.fromfile(a.eligibility_mask,dtype=np.uint8)
    if mask.shape!=(ROWS,) or not np.isin(mask,[0,1]).all() or int(mask.sum())!=606:
        raise ValueError("source-scoped eligible mask is not identical")
    selected=[(i,r) for i,r in enumerate(rows) if mask[i]]
    if any(r["loss_family"]!="first_byte" or not r["scoring_eligible"]
           for _,r in selected):
        raise ValueError("non-ordinary row promoted into first-hop comparison")
    mp=json.loads(a.map.read_text(encoding="utf-8"))
    mapping=np.asarray(mp["source_to_student_or_residual"],dtype=np.int32)
    if mapping.shape!=(SOURCE_WIDTH,) or int((mapping==TARGET_WIDTH).sum())!=3106 or 1 in mapping:
        raise ValueError("native BPM map changed")
    inbound=np.bincount(mapping,minlength=TARGET_WIDTH+1)
    report={
        "schema":"tensor64-real-C1-Ultra16K-firsthop-gold-probability-audit-v1",
        "evidence":"REAL_POSTTRAINED_LFM_TEACHER_F32_LOGPROBS_C1_SCORING_ONLY",
        "source_shas":{"bf16":BF16_SHA,"q8":Q8_SHA,"map":MAP_SHA,"mask":MASK_SHA,
                       "row_index":rowsha,"scorer_binary":reqsha},
        "eligible_position_count":len(selected),
        "Ultra_ordinary_IDs_with_no_source_firsthop_inbound_tokens":
            int(np.sum(inbound[2:TARGET_WIDTH]==0)),
        "BF16":summarize_selected(logp_matrix(a.bf16),selected,mapping),
        "Q8":summarize_selected(logp_matrix(a.q8),selected,mapping),
        "firsthop_cannot_represent_multi_teacher_token_completion_exactly":True,
        "model_weights_loaded":False,"GPU_used":False,
        "student_training_authorized":False,
        "raw_source_text_or_per_position_scores_saved":False,
    }
    with a.output.open("x",encoding="utf-8") as f:
        json.dump(report,f,sort_keys=True,indent=2);f.write("\n")
    if json.loads(a.output.read_text(encoding="utf-8"))!=report:
        raise IOError("report readback mismatch")
    print(json.dumps({"report_sha256":filehash(a.output),
                      "n":len(selected),
                      "BF16":{k:v for k,v in report["BF16"].items() if k!="metrics"},
                      "BF16_prob_metrics":report["BF16"]["metrics"]["student_BPM_gold_prob"],
                      "Q8":{k:v for k,v in report["Q8"].items() if k!="metrics"},
                      "unreachable_Ultra_ids":report["Ultra_ordinary_IDs_with_no_source_firsthop_inbound_tokens"]},
                     sort_keys=True))

if __name__=="__main__":
    main()
