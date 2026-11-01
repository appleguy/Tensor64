#!/usr/bin/env python3
"""CPU-only first-hop Ultra16K adaptive top-K cache sizing from real LFM BF16.

Sizes exact FP64 projected probability mass before any FP16 quantization.
This does not store a teacher cache or authorize production student training.
Only aggregate cache-capacity estimates are retained.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
from measure_native_ultra_bpm_c1_v1 import (
    checked_file,filehash,logp_matrix,distribution,quantiles,
    BF16_SHA,MAP_SHA,MASK_SHA,ROWS,TARGET_WIDTH
)

def main():
    p=argparse.ArgumentParser()
    for arg in ("bf16","map","eligibility-mask","output"):
        p.add_argument("--"+arg,type=Path,required=True)
    args=p.parse_args()
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError("create-only aggregate result")
    for f,h in ((args.bf16,BF16_SHA),(args.map,MAP_SHA),
                (args.eligibility_mask,MASK_SHA)):
        checked_file(f,h)
    mask=np.fromfile(args.eligibility_mask,dtype=np.uint8)
    if mask.shape!=(ROWS,) or not np.isin(mask,[0,1]).all() or int(mask.sum())!=606:
        raise ValueError("qualified first-byte C1 mask changed")
    m=json.loads(args.map.read_text(encoding="utf-8"))
    mapping=np.asarray(m["source_to_student_or_residual"],dtype=np.int32)
    if mapping.shape!=(128000,) or int((mapping==16384).sum())!=3106 or 1 in mapping:
        raise ValueError("original Ultra map not qualified")
    logits=logp_matrix(args.bf16)
    thresholds=(.99,.995,.999)
    records={str(t):[] for t in thresholds}
    residuals=[];n=0
    for i in range(ROWS):
        if not mask[i]:continue
        p,mass=distribution(logits[i])
        bpm=np.bincount(mapping,weights=p,minlength=TARGET_WIDTH+1)
        residual=float(bpm[-1]/mass)
        if residual>.005:continue
        q=np.sort(bpm[:-1])[::-1]/(mass-bpm[-1])
        cum=np.cumsum(q)
        if abs(float(cum[-1])-1)>1e-8:
            raise ValueError("sum of student conditional probabilities wrong")
        for t in thresholds:
            k=int(np.searchsorted(cum,t,side="left"))+1
            if k>TARGET_WIDTH:raise ValueError("failed target retention")
            records[str(t)].append(k)
        residuals.append(residual); n+=1
    if n!=604:
        raise ValueError("unexpected real BF16 <=0.5% residual position count")
    # One variable-length entry = 16-bit ID + 16-bit probability, plus a
    # 32-bit tail bucket. File framing/metadata/quantization not included.
    payload={}
    for t,ks in records.items():
        avg=float(np.mean(ks))
        payload[t]={
            "required_k":quantiles(ks),
            "fraction_k_le_32":float(np.mean(np.asarray(ks)<=32)),
            "fraction_k_le_128":float(np.mean(np.asarray(ks)<=128)),
            "fraction_k_le_512":float(np.mean(np.asarray(ks)<=512)),
            "mean_ideal_payload_bytes_per_row":4*avg+4,
            "full_16K_float16_bytes_per_row":2*TARGET_WIDTH,
            "analytic_compression_ratio":(2*TARGET_WIDTH)/(4*avg+4)
        }
    output={
        "schema":"tensor64-posttrained-LFM-Ultra16K-real-C1-adaptive-topk-retention-v1",
        "evidence":"REAL_BF16_SOURCE_LOGPROBS_FIRSTHOP_SCORING_ONLY",
        "bf16_sha256":BF16_SHA,"bpm_map_sha256":MAP_SHA,
        "eligible_mask_sha256":MASK_SHA,
        "qualified_firstbyte_rows":606,
        "passed_firsthop_residual_le_0_005":n,
        "residual_mass":quantiles(residuals),
        "cache_payload_analytic_only_no_implementation":True,
        "topk_tail_group_must_be_preserved_and_validated":True,
        "quantization_error_not_included":True,
        "multi_token_likelihood_not_established":True,
        "student_training_allowed":False,
        "retention":payload
    }
    with args.output.open("x",encoding="utf-8") as f:
        json.dump(output,f,sort_keys=True,indent=2);f.write("\n")
    print(json.dumps({"receipt_sha256":filehash(args.output),
                      "valid_rows":n,"retention":payload},sort_keys=True))

if __name__=="__main__":main()
