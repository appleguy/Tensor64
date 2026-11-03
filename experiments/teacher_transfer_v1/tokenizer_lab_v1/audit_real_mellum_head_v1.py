#!/usr/bin/env python3
"""Independent CPU oracle for full REAL Mellum2 teacher native logprob row.

Cross-check every one of 98,304 JSON entries against pinned indexed float32
binary. Project all probabilities to the ORIGINAL structural student first-hop
map plus explicit analytic residual, without top-K normalization or KD claims.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import struct

WIDTH=98304
STUDENT=16384
RESIDUAL=16384
MAX_FLOAT32_DIFF=0.0002

def sha(path):
    d=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(4<<20),b""):d.update(chunk)
    return d.hexdigest()

def exact(path,expected):
    actual=sha(path)
    if actual!=expected:
        raise RuntimeError(f"Source SHA pin mismatch: {path.name}")
    return actual

def oracle(raw,logbytes,mapping):
    doc=json.loads(raw)
    arr=doc["completion_probabilities"][0]["top_logprobs"]
    if len(arr)!=WIDTH:raise ValueError("Not a complete original source head")
    if len(logbytes)!=WIDTH*4 or len(mapping)!=WIDTH:
        raise ValueError("Binary or native-map width mismatch")
    decoded=struct.unpack("<"+str(WIDTH)+"f",logbytes)
    by_id={}
    for row in arr:
        i=row["id"]
        v=float(row["logprob"])
        if not isinstance(i,int) or not 0<=i<WIDTH or i in by_id:
            raise ValueError("Duplicate/out of range source ID")
        if not math.isfinite(v) or v>1e-5:
            raise ValueError("Unqualified native logprob")
        by_id[i]=v
    if set(by_id)!=set(range(WIDTH)):
        raise ValueError("Missing original source model IDs")
    worst=0.
    p=[]
    for i in range(WIDTH):
        v=by_id[i]
        delta=abs(v-float(decoded[i]))
        worst=max(worst,delta)
        if delta>MAX_FLOAT32_DIFF:
            raise ValueError("Raw JSON and little-endian ID-indexed float32 differ")
        p.append(math.exp(v) if v>-745 else 0.)
    total=math.fsum(p)
    bins=[0.0]*(STUDENT+1)
    residual_independent=[]
    for i,x in enumerate(p):
        sid=mapping[i]
        if not isinstance(sid,int) or not 2<=sid<=RESIDUAL:
            raise ValueError("Invalid structural native-to-student map")
        bins[sid]+=x
        if sid==RESIDUAL:residual_independent.append(x)
    second_mass=math.fsum(bins)
    residual=math.fsum(residual_independent)
    if abs(total-second_mass)>1e-8 or abs(residual-bins[RESIDUAL])>1e-8:
        raise RuntimeError("Full-head projection mass/residual mismatch")
    if bins[0] or bins[1]:
        raise RuntimeError("Invalid EOS0/PAD1 first-hop incoming mass")
    return {
      "source_original_head_width":WIDTH,
      "source_logprob_count":len(by_id),
      "eos28_raw_source_probability":p[28],
      "native_EOS28_firsthop_to_residual":mapping[28]==RESIDUAL,
      "source_mass_original_no_renorm":total,
      "projected_total_mass_no_renorm":second_mass,
      "projected_firsthop_residual_mass_no_renorm":bins[RESIDUAL],
      "projected_firsthop_ordinary_mass_no_renorm":math.fsum(bins[2:STUDENT]),
      "firsthop_residual_fraction_of_observed_mass":bins[RESIDUAL]/total,
      "student_ordinary_inbound_positive":sum(x>0 for x in bins[2:STUDENT]),
      "student_eos0_mass":bins[0],"student_pad1_mass":bins[1],
      "max_float32_id_indexed_logprob_diff":worst,
      "json_and_f32_index_identity_checked_all_98304":True,
      "no_KD_qualified":True,
      "no_multi_native_continuation_qualified":True,
    }

def run(args):
    if args.out.exists():raise FileExistsError("Write-once independent oracle output occupied")
    readback=json.loads((args.original/"FULLHEAD_PROBE_RESULT.json").read_text(encoding="utf-8"))
    origsha=exact(args.original/"FULLHEAD_PROBE_RESULT.json",args.original_result_sha)
    rawpath=args.original/"FULL_HEAD_NATIVE_RESPONSE_PRIVATE.json"
    logpath=args.original/"FULL_HEAD_LOGP_98304_PRIVATE.f32le"
    rawsha=exact(rawpath,readback["fullhead_response_sha256"])
    binsha=exact(logpath,readback["fullhead_original_index_f32le_sha256"])
    agg=json.loads((args.maps/"AGGREGATE.json").read_text(encoding="utf-8"))
    expected=agg["models"]["Mellum2"]["mapping_sha256"]
    map_path=args.maps/"Mellum2_PRIVATE_FULL_NATIVE_HEAD_MAP_V1.json"
    mapsha=exact(map_path,expected)
    mapping=json.loads(map_path.read_text(encoding="utf-8"))["native_to_student_or_residual"]
    result=oracle(rawpath.read_text(encoding="utf-8"),logpath.read_bytes(),mapping)
    result.update({
      "schema":"t64-actual-mellum-source-complete-head-independent-CPU-static-firsthop-v1",
      "source_role":"one bounded source-model conditional prefix, NOT training-ready KD targets",
      "source_teacher_model":"Mellum2 Instruct Q8 original native 98304 head",
      "fullhead_gpu1_original_receipt_sha256":origsha,
      "full_native_json_sha256":rawsha,
      "full_native_logp_f32le_sha256":binsha,
      "original_source_map_sha256":mapsha,
      "original_source_map_aggregate_sha256":sha(args.maps/"AGGREGATE.json"),
      "CPU_only_no_new_GPU_lease_or_training":True,
      "original_private_artifacts_unchanged":True,
      "teacher_EOS28_not_mapped_to_student_EOS0":True,
      "general_conditional_teacher_likelihood_not_proven":True,
      "source_family_and_semantic_lockbox_not_proven":True,
    })
    args.out.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
    with args.out.open("x",encoding="utf-8") as f:
        json.dump(result,f,indent=2,sort_keys=True)
        f.write("\n")
    print("MELLUM_FULLHEAD_INDEPENDENT_CPU_PROVEN",json.dumps({
        "mass":result["source_mass_original_no_renorm"],
        "residual":result["projected_firsthop_residual_mass_no_renorm"],
        "residual_fraction":result["firsthop_residual_fraction_of_observed_mass"],
        "mapping_eos_is_residual":result["native_EOS28_firsthop_to_residual"],
        "out_sha256":sha(args.out),
    },sort_keys=True))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--original",type=Path,required=True)
    p.add_argument("--original-result-sha",required=True)
    p.add_argument("--maps",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
if __name__=="__main__":main()
