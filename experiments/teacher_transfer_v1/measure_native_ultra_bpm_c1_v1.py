#!/usr/bin/env python3
"""Source-scoped real-LFM BF16/Q8 native full-logp -> Ultra 16K BPM diagnostics.

CPU-only streaming probability projection, no model/GPU, no new teacher targets,
and NO student-training authorization. Only aggregate statistics are persisted.
The first-hop byte-prefix mapping remains an approximation when a student token
spans multiple teacher tokens; EOS/assistant serialization is not equated.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import struct
import time

import numpy as np

BF16_SHA="0fcbd78a8ac1757e94161fae8ba4bf5f662cefac8bec797b0931a0745bdf44aa"
Q8_SHA="97118609f80386510f50008ad0905efad090ad752d853275a29d076e065d7562"
MAP_SHA="9c6db7ff93bb9801f57466705f08e3de9d460122036e568e7380607b47b8e3c7"
MASK_SHA="499d4cec57f5b623265bdd87b26cb5d01528e54d1b3d50c51c921b32f242b680"
SOURCE_WIDTH=128_000
TARGET_WIDTH=16_384
ROWS=660
EXPECTED_ELIGIBLE=606
THRESHOLDS=(0.001,0.005,0.01,0.05)
TOP_K=(32,64,128)

def filehash(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(8<<20),b""):
            h.update(chunk)
    return h.hexdigest()

def checked_file(path, digest):
    if not path.is_file() or path.is_symlink():
        raise ValueError("required original evidence is missing/nonregular")
    if filehash(path)!=digest:
        raise ValueError("original source SHA mismatch: "+str(path))

def logp_matrix(path):
    with path.open("rb") as f:
        head=f.read(20)
    if len(head)!=20 or head[:8]!=b"T64LP001":
        raise ValueError("native teacher header malformed")
    width, n = struct.unpack("<IQ",head[8:])
    if width!=SOURCE_WIDTH or n!=ROWS or path.stat().st_size!=20+n*width*4:
        raise ValueError("native teacher width or row count changed")
    return np.memmap(path,dtype="<f4",mode="r",offset=20,shape=(ROWS,SOURCE_WIDTH))

def distribution(arr):
    a=np.asarray(arr,dtype=np.float64)
    if not bool(np.all(np.isfinite(a))) or float(a.max())>0.0001:
        raise ValueError("nonfinite or invalid native teacher logp")
    native=np.exp(a)
    mass=float(native.sum())
    if not math.isfinite(mass) or abs(mass-1)>0.00005:
        raise ValueError("original native full softmax not normalized")
    return native, mass

def quantiles(vals):
    v=np.asarray(vals,dtype=np.float64)
    if not v.size: raise ValueError("no values to summarize")
    return {"count":int(v.size),"mean":float(v.mean()),
            "min":float(v.min()),"p50":float(np.median(v)),
            "p95":float(np.quantile(v,.95)),
            "p99":float(np.quantile(v,.99)),
            "max":float(v.max())}

def top_mass(p, k):
    return float(np.partition(p,-k)[-k:].sum())

def main():
    ap=argparse.ArgumentParser()
    for arg in ("bf16","q8","map","eligibility-mask","output"):
        ap.add_argument("--"+arg,type=Path,required=True)
    a=ap.parse_args()
    if a.output.exists() or a.output.is_symlink():
        raise FileExistsError("no overwrite of score-only evidence")
    for p,h in ((a.bf16,BF16_SHA),(a.q8,Q8_SHA),(a.map,MAP_SHA),
                (a.eligibility_mask,MASK_SHA)):
        checked_file(p,h)
    mapping_json=json.loads(a.map.read_text(encoding="utf-8"))
    if (mapping_json.get("student_sha256")!="b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98"
        or mapping_json.get("source_sha256")!="c4687c0046da6579aba6f9aa713e9bed61e5fd210b0e012028ae57751d028689"):
        raise ValueError("source Ultra/teacher tokenizer pin changed")
    mapping=np.array(mapping_json["source_to_student_or_residual"],dtype=np.int32)
    if (mapping.shape!=(SOURCE_WIDTH,) or np.any(mapping<0)
        or np.any(mapping>TARGET_WIDTH) or np.any(mapping==1)
        or int((mapping==TARGET_WIDTH).sum())!=3106
        or mapping[124900]!=0):
        raise ValueError("BPM map EOS/PAD/residual contract changed")
    mask=np.fromfile(a.eligibility_mask,dtype=np.uint8)
    if mask.shape!=(ROWS,) or not np.isin(mask,[0,1]).all() or int(mask.sum())!=EXPECTED_ELIGIBLE:
        raise ValueError("original qualified C1 first-byte mask drift")
    bf16=logp_matrix(a.bf16);q8=logp_matrix(a.q8)
    metrics={"all_scoring_positions":[],"existing_firstbyte_eligible_positions":[]}
    metrics={name:{"residual_bf16":[],"residual_q8":[],"eos_bf16":[],
                   "entropy_conditional_bits":[],"top32":[],"top64":[],"top128":[],
                   "conditional_bf16_q8_KL_nats":[],"conditional_bf16_q8_L1":[],
                   "native_BF16_Q8_KL_nats":[]} for name in metrics}
    max_mass_error=0.0
    max_conservation_error=0.0
    max_pad_mass=0.0
    started=time.perf_counter()
    for i in range(ROWS):
        bp,bmass=distribution(bf16[i])
        qp,qmass=distribution(q8[i])
        max_mass_error=max(max_mass_error,abs(1-bmass),abs(1-qmass))
        bproj=np.bincount(mapping,weights=bp,minlength=TARGET_WIDTH+1)
        qproj=np.bincount(mapping,weights=qp,minlength=TARGET_WIDTH+1)
        max_conservation_error=max(max_conservation_error,
            abs(float(bproj.sum())-bmass),abs(float(qproj.sum())-qmass))
        max_pad_mass=max(max_pad_mass,float(bproj[1]),float(qproj[1]))
        bproj/=bmass; qproj/=qmass
        bres=float(bproj[-1]); qres=float(qproj[-1])
        if bres>=1 or qres>=1:raise ValueError("all mass orphaned")
        bcond=bproj[:-1]/(1-bres)
        qcond=qproj[:-1]/(1-qres)
        nonzero=bcond>0
        entropy=-float(np.sum(bcond[nonzero]*np.log2(bcond[nonzero])))
        # Compare probability distributions with matched source prefixes.
        kl=float(np.sum(bcond[nonzero]*
                        np.log(bcond[nonzero]/np.maximum(qcond[nonzero],1e-300))))
        native_valid=bp>0
        native_kl=float(np.sum(bp[native_valid]/
            bmass*np.log((bp[native_valid]/bmass)/
                          np.maximum(qp[native_valid]/qmass,1e-300))))
        l1=float(np.sum(np.abs(bcond-qcond)))
        row=dict(residual_bf16=bres,residual_q8=qres,
                 eos_bf16=float(bproj[0]),entropy_conditional_bits=entropy,
                 top32=top_mass(bcond,32),top64=top_mass(bcond,64),
                 top128=top_mass(bcond,128),
                 conditional_bf16_q8_KL_nats=kl,
                 conditional_bf16_q8_L1=l1,
                 native_BF16_Q8_KL_nats=native_kl)
        for val in ("all_scoring_positions",
                    "existing_firstbyte_eligible_positions" if mask[i] else None):
            if val:
                for name,v in row.items():metrics[val][name].append(v)
    if max_pad_mass!=0 or max_conservation_error>2e-9:
        raise ValueError("student PAD receives mass or projection loses source mass")
    subsets={}
    for name, m in metrics.items():
        thresholds={}
        for t in THRESHOLDS:
            ok_b=np.array(m["residual_bf16"])<=t
            ok_q=np.array(m["residual_q8"])<=t
            thresholds[str(t)]={"bf16_rows_passing":int(ok_b.sum()),
                                "q8_rows_passing":int(ok_q.sum()),
                                "both_rows_passing":int((ok_b & ok_q).sum()),
                                "total_rows":len(ok_b)}
        subsets[name]={"metrics":{key:quantiles(vals) for key, vals in m.items()},
                       "residual_thresholds":thresholds}
    report={"schema":"tensor64-posttrained-LFM-C1-BF16-Q8-to-native-Ultra16K-BPM-real-firsthop-v1",
            "evidence":"REAL_SOURCE_LOGPROBS_CPU_REPROJECTION_UNCLEAN_C1_SCORE_ONLY",
            "inputs":{"bf16_full_native_logp_sha256":BF16_SHA,
                      "q8_full_native_logp_sha256":Q8_SHA,
                      "LFM_to_real_Ultra_native_BPM_map_sha256":MAP_SHA,
                      "existing_firstbyte_mask_sha256":MASK_SHA},
            "source_positions":ROWS, "existing_firstbyte_eligible_positions":EXPECTED_ELIGIBLE,
            "firsthop_not_exact_multitoken_student_probability":True,
            "conditional_projection_excludes_residual_not_native_special_EOS":True,
            "native_chat_eot_not_authorized_as_ultra_student_EOS":True,
            "global_disjointness_and_student_training_approved":False,
            "no_gpu_used":True,"no_models_loaded":True,
            "elapsed_seconds":time.perf_counter()-started,
            "max_native_f32_mass_error":max_mass_error,
            "max_projection_mass_conservation_error":max_conservation_error,
            "max_ultra_PAD_mass":max_pad_mass,
            "subsets":subsets}
    with a.output.open("x",encoding="utf-8") as f:
        json.dump(report,f,indent=2,sort_keys=True)
        f.write("\n")
    if json.loads(a.output.read_text(encoding="utf-8"))!=report:
        raise IOError("aggregate report readback failed")
    print(json.dumps({"report_sha256":filehash(a.output),
                      "all_residual":subsets["all_scoring_positions"]["metrics"]["residual_bf16"],
                      "eligible_residual":subsets["existing_firstbyte_eligible_positions"]["metrics"]["residual_bf16"],
                      "eligible_thresholds":subsets["existing_firstbyte_eligible_positions"]["residual_thresholds"],
                      "eligible_top32":subsets["existing_firstbyte_eligible_positions"]["metrics"]["top32"],
                      "eligible_entropy_bits":subsets["existing_firstbyte_eligible_positions"]["metrics"]["entropy_conditional_bits"],
                      "all_native_BF16_to_Q8_KL":subsets["all_scoring_positions"]["metrics"]["native_BF16_Q8_KL_nats"],
                      "max_pad_mass":max_pad_mass,"duration_seconds":report["elapsed_seconds"]},
                     sort_keys=True))

if __name__=="__main__":
    main()
