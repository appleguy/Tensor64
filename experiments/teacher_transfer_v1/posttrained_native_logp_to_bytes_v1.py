#!/usr/bin/env python3
"""Native full-logp -> 258 event target shard, preserving source residual/EOT.

Reads existing T64LP001 full 128K/131K native teacher log-probabilities and
our verified C1 T64RQ002 request/index. Projections are exact first-byte
categorical events, not teacher->student full-token KL. Synthetic/unverified
scorer inputs never become production training data.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import struct
from typing import Any

import numpy as np

import posttrained_c1_scoring_requests_v1 as c1
import instruction_posttrained_tokenizer_audit_v1 as pins
import instruction_posttrained_firstbyte_kd_v1 as byte

SCHEMA="tensor64-c1-native-full-logp-to-byte-targets-v1"
LP_MAGIC=b"T64LP001"
LP_HDR_LEN=20
EVENT_MAP_SHA={
 "nemotron-post":"c6e8a92647dbba53bd2d0269e10e08a31df98198ad3bdf38c156543c9df55bcb",
 "lfm-post":"9299eb4591e64545f21782173b23d683d5ca1145121565a65de57f47c102acdd"
}

def sha(path:Path)->str:return pins.digest(path)

def check_logp_file(path:Path,model:str,expected_rows:int)->np.memmap:
    if not path.is_file() or path.is_symlink():
        raise ValueError("full teacher logits absent or symlinked")
    with path.open("rb") as stream:
        hdr=stream.read(LP_HDR_LEN)
    if len(hdr)!=LP_HDR_LEN or hdr[:8]!=LP_MAGIC:
        raise ValueError("invalid full-native teacher logp header")
    width,n=struct.unpack("<IQ",hdr[8:])
    if width!=pins.PINS[model]["output_width"] or n!=expected_rows:
        raise ValueError("wrong checkpoint native output width or scorer row count")
    if path.stat().st_size!=LP_HDR_LEN+n*width*4:
        raise ValueError("truncated/trailing full native logp file")
    return np.memmap(path,mode="r",dtype="<f4",offset=LP_HDR_LEN,
                     shape=(n,width))

def check_source_event_map(path:Path,model:str):
    if sha(path)!=EVENT_MAP_SHA[model]:
        raise ValueError("native teacher full-vocab event routing has drifted")
    ids=np.fromfile(path,dtype="<u2")
    if ids.shape!=(pins.PINS[model]["output_width"],) or (
       np.min(ids)<0 or np.max(ids)>=byte.TOTAL_EVENTS):
        raise ValueError("event map source width/classes changed")
    if ids[pins.PINS[model]["eos_id"]]!=byte.CHAT_EOT:
        raise ValueError("model native chat EOT identity changed")
    return ids

def project_full_logp(logp:np.ndarray,source_event_ids:np.ndarray):
    l=np.asarray(logp,dtype=np.float64)
    if l.ndim!=1 or l.shape!=source_event_ids.shape:
        raise ValueError("need *full* native logp row, not topK")
    if not np.all(np.isfinite(l)) or np.max(l)>1e-3:
        raise ValueError("nonfinite or improperly normalized native logp")
    native_p=np.exp(l)
    mass=float(np.sum(native_p,dtype=np.float64))
    if not math.isfinite(mass) or abs(mass-1)>5e-5:
        raise ValueError("teacher full native probability mass not normalized")
    out=np.bincount(source_event_ids,weights=native_p,
                    minlength=byte.TOTAL_EVENTS).astype(np.float64)
    if abs(np.sum(out)-mass)>5e-10:
        raise ValueError("full native mass not conserved by source event map")
    # FP32 logprobs have tiny rounding loss. Normalize only after it has
    # been bounded and measured (not after source top-K truncation).
    out/=mass
    if np.min(out)<0 or abs(np.sum(out)-1)>2e-12:
        raise AssertionError("invalid event target output")
    return out,mass

def read_optional_nll_receipt(path:Path|None, reqs, batch:list[dict]):
    if path is None:return None
    if not path.is_file() or path.is_symlink():
        raise ValueError("scorer row-NLL receipt missing")
    records=c1.jsonl(path)
    if len(records)!=len(batch):
        raise ValueError("scorer NLL row count mismatches full logits")
    all_names=[(name,row) for name,_,rows in reqs for row in rows]
    for i,(score,(name,row),target) in enumerate(zip(records,all_names,batch)):
        p,st,gold,stid=row
        if (score.get("window_id")!=name or score.get("token_index")!=st or
            score.get("gold_teacher_id")!=gold):
            raise ValueError("native score JSON and request row identity mismatch")
        if not math.isfinite(float(score["gold_nll_nats"])) or abs(
             float(score["gold_nll_nats"])-target["teacher_gold_nll"])>1e-4:
            raise ValueError("full log-prob row and scorer gold NLL disagree")
    return sha(path)

def run(request_root:Path,model_root:Path,kind:str,logp_path:Path,
        out:Path,*,scorer_json:Path|None=None,special_threshold:float=0.05):
    if out.exists() or out.is_symlink():
        raise FileExistsError("target shard output must be create-only")
    if not 0<=special_threshold<1:
        raise ValueError("invalid teacher special eligibility threshold")
    pin=pins.PINS[kind]
    manifest=json.loads((request_root/"MANIFEST.json").read_text())
    if (manifest["schema"]!=c1.SCHEMA or
        manifest["teacher_model_revision"]!=pin["rev"] or
        manifest["teacher_tokenizer_sha256"]!=pin["sha"] or
        manifest["real_native_teacher_logits_measured"] is not False or
        manifest["production_training_authorized"] is not False):
        raise ValueError("native source request identity/role changed")
    reqpath=request_root/"requests.bin"
    if sha(reqpath)!=manifest["teacher_scoring_request_sha256"]:
        raise ValueError("native input request checksum changed")
    reqs=c1.readback_requests(reqpath.read_bytes())
    index_path=request_root/"row_index.jsonl"
    if sha(index_path)!=manifest["row_index_sha256"]:
        raise ValueError("C1 row-index checksum changed")
    index=c1.jsonl(index_path)
    if len(index)!=len(reqs):
        raise ValueError("C1 row-index requests mismatch")
    expected=sum(len(req[2]) for req in reqs)
    logfile=check_logp_file(logp_path,kind,expected)
    event_map=check_source_event_map(model_root/"firstbyte-001"/
                   (kind+"-byte-events.u16"),kind)
    targets=np.empty((expected,byte.TOTAL_EVENTS),dtype=np.float32)
    positions=np.empty((expected,),dtype=np.uint32)
    # Mask 1 only for source-aligned nonterminal and genuinely low-special row.
    eligibility=np.zeros((expected,),dtype=np.uint8)
    line_receipts=[]
    rows_for_scorer=[]
    counts=Counter()
    cursor=0
    source_mass_error=0.0
    for (name,prompt,request_rows),meta in zip(reqs,index):
        if name!=meta["sample_id"] or len(request_rows)!=len(meta["row_receipts"]):
            raise ValueError("C1 request row provenance changed")
        for req_row,receipt in zip(request_rows,meta["row_receipts"]):
            p,student_pos,gold_teacher,gold_student=req_row
            if (p!=receipt["teacher_logits_index"] or
                student_pos!=receipt["student_position"] or
                gold_teacher!=receipt["source_native_gold_id"] or
                gold_student!=receipt["student_native_gold_id"]):
                raise ValueError("request sidecar row mismatch")
            out_q,raw_mass=project_full_logp(logfile[cursor],event_map)
            source_mass_error=max(source_mass_error,abs(raw_mass-1))
            gold_nll=-float(logfile[cursor,gold_teacher])
            special=float(out_q[byte.CHAT_EOT]+out_q[byte.UNRESOLVED])
            aligned=bool(receipt["scoring_eligible"])
            is_terminal=receipt["loss_family"]!="first_byte"
            allowed=bool(aligned and not is_terminal and special<=special_threshold)
            if is_terminal:
                counts["terminal_diagnostics"]+=1
                if gold_student!=0:
                    raise ValueError("terminal diagnostic is not an Ultra EOS")
            elif not aligned:
                raise ValueError("unaligned student label entered scorer rows")
            elif allowed:
                counts["strict_ordinary_byte_targets"]+=1
            else:
                counts["rejected_high_special_mass"]+=1
            targets[cursor]=out_q.astype(np.float32)
            positions[cursor]=student_pos
            eligibility[cursor]=int(allowed)
            row_meta={
                "row_ordinal":cursor,"sample_id":name,
                "teacher_gold_native_id":gold_teacher,
                "student_gold_native_id":gold_student,
                "student_global_position":student_pos,
                "teacher_native_gold_nll_nats":gold_nll,
                "teacher_special_mass":special,
                "teacher_eot_mass":float(out_q[byte.CHAT_EOT]),
                "teacher_unknown_or_special_mass":float(out_q[byte.UNRESOLVED]),
                "native_full_mass_before_f32_roundoff_correction":raw_mass,
                "student_target_byte_prefix_sha256":receipt["assistant_byte_prefix_sha256"],
                "source_role":"train","source_lineage_sha256":meta["record_lineage_sha256"],
                "admissible_strict_byte_target":allowed,
                "terminal_diagnostic_only":is_terminal,
                "dropped_special_threshold":bool(aligned and not allowed),
            }
            line_receipts.append(row_meta)
            rows_for_scorer.append({"teacher_gold_nll":gold_nll})
            cursor+=1
    if cursor!=expected or counts["terminal_diagnostics"]!=21:
        raise ValueError("wrong C1 scored row coverage")
    scorer_sha=read_optional_nll_receipt(scorer_json,reqs,rows_for_scorer)
    if len(set(positions.tolist()))!=expected:
        raise ValueError("student position accidentally scored twice")
    valid=positions[eligibility.astype(bool)]
    if len(valid)!=counts["strict_ordinary_byte_targets"]:
        raise AssertionError("accepted byte target count mismatch")
    out.mkdir(parents=True,mode=0o700,exist_ok=False)
    files={
        "byte_targets.f32le": targets.astype("<f4").tobytes(),
        "student_global_positions.u32le": positions.astype("<u4").tobytes(),
        "strict_byte_target_mask.u8": eligibility.tobytes(),
        "ROW_RECEIPTS.jsonl":b"".join(c1.json_line(x) for x in line_receipts),
    }
    for name,data in files.items():
        with (out/name).open("xb") as f:f.write(data)
    report={
        "schema":SCHEMA,
        "evidence":"SOURCE_LOGP_PROJECTED_NEEDS_INDEPENDENT_NATIVE_SCORER_PROOF",
        "not_student_training_ready":True,
        "C1_scoped_source_role_only":"train",
        "C1_immutable_manifest_sha256":c1.EXPECTED_C1_SHA,
        "source_teacher_model":pin["repo"],"source_teacher_revision":pin["rev"],
        "source_teacher_tokenizer_sha256":pin["sha"],
        "source_teacher_chat_template_sha256":pin["template_sha"],
        "teacher_expected_native_output_width":pin["output_width"],
        "teacher_source_full_logp_sha256":sha(logp_path),
        "teacher_source_T64RQ002_sha256":sha(reqpath),
        "teacher_source_event_map_sha256":EVENT_MAP_SHA[kind],
        "teacher_scorer_NLL_jsonl_sha256":scorer_sha,
        "student_tokenizer_sha256":pins.STUDENT_SHA,
        "terminal_teacher_EOT_not_ULTRA_EOS":True,
        "source_full_logp_rows":expected,
        "source_full_logp_mass_max_abs_error":source_mass_error,
        "teacher_special_probability_threshold":special_threshold,
        "statistics":dict(counts),
        "output_files":{n:{"bytes":len(b),"sha256":c1.sha_bytes(b)} for n,b in files.items()},
        "limitations":["No native GGUF/HF tokenizer parity proof supplied in this module.",
                       "No real checkpoint/runtime/source execution receipt authenticated by this projector.",
                       "Not proof of data global disjointness or eligibility for production training.",
                       "Ordinary-byte auxiliary ignores native teacher EOT, keeps Ultra EOS CE-only."],
    }
    path=out/"MANIFEST.json"
    with path.open("x") as f:json.dump(report,f,sort_keys=True,indent=2)
    for name,receipt in report["output_files"].items():
        if sha(out/name)!=receipt["sha256"]:
            raise IOError("projected target shard failed disk readback")
    if json.loads(path.read_text())!=report:
        raise IOError("manifest disk readback failed")
    print(json.dumps({"output":str(out),"manifest_sha256":sha(path),
        "rows":expected,"valid_byte_positions":len(valid),
        "terminal_diagnostics":counts["terminal_diagnostics"],
        "rejected_high_teacher_special_mass":counts["rejected_high_special_mass"],
        "max_native_probability_mass_roundoff":source_mass_error},indent=2))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--request-root",type=Path,required=True)
    p.add_argument("--model-root",type=Path,required=True)
    p.add_argument("--kind",choices=sorted(EVENT_MAP_SHA),required=True)
    p.add_argument("--full-logp",type=Path,required=True)
    p.add_argument("--scorer-json",type=Path)
    p.add_argument("--threshold",type=float,default=0.05)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    run(a.request_root,a.model_root,a.kind,a.full_logp,a.out,
        scorer_json=a.scorer_json,special_threshold=a.threshold)

if __name__=="__main__":
    main()
