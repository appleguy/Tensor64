"""Strict Qwen full-head validation and four-query-per-server lifecycle control.

Injected server and scorer; this module DOES NOT load weights, reserve
inference capacity or acquire GPU leases. Full source head required before
first-hop mapping. The accepted result is never created on partial failure.
"""
from __future__ import annotations
from contextlib import AbstractContextManager
import hashlib,json,math,os
from pathlib import Path
from typing import Callable,Sequence

QWEN_NATIVE_WIDTH=248320
ULTRA_WIDTH=16384
QWEN_ASSISTANT_EOS=248046


def sha(p:Path):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):
            h.update(b)
    return h.hexdigest()


def validate_map(mapping:Sequence[int],width:int,student_width:int,
                 answer_end_id:int):
    if len(mapping)!=width or not 0<=answer_end_id<width:
        raise ValueError("Full native ID mapping needed")
    if mapping[answer_end_id]!=0:
        raise ValueError("Answer-end source ID must map to Ultra EOS0")
    if any(type(i)!=int or i<0 or i>student_width for i in mapping):
        raise ValueError("Invalid source output map")
    if 1 in mapping:
        raise ValueError("Source probability must never reach student PAD1")


def normalize_response(response:dict,mapping:Sequence[int],
                       width:int=QWEN_NATIVE_WIDTH,
                       student_width:int=ULTRA_WIDTH,
                       answer_end_id:int=QWEN_ASSISTANT_EOS):
    validate_map(mapping,width,student_width,answer_end_id)
    if not isinstance(response,dict):
        raise ValueError("No JSON response dict")
    rows=response.get("completion_probabilities")
    if not isinstance(rows,list) or len(rows)!=1 or not isinstance(rows[0],dict):
        raise ValueError("One and only one scoring position required")
    records=rows[0].get("top_logprobs")
    if not isinstance(records,list) or len(records)!=width:
        raise ValueError("Full native output head missing/truncated")
    seen=bytearray(width)
    vals=[0.0]*width
    for entry in records:
        if not isinstance(entry,dict):
            raise ValueError("Bad native output entry")
        idx=entry.get("id")
        lp=entry.get("logprob")
        if type(idx)!=int or idx<0 or idx>=width or seen[idx]:
            raise ValueError("Duplicate/missing/out-of-range native ID")
        if type(lp) not in (float,int) or math.isnan(lp) or lp>1e-5:
            raise ValueError("Invalid full native logprob")
        seen[idx]=1
        vals[idx]=math.exp(lp) if math.isfinite(lp) else 0.
    if not all(seen):
        raise ValueError("Original source head not complete")
    raw=math.fsum(vals)
    if not math.isfinite(raw) or raw<=0 or abs(raw-1)>0.001:
        raise ValueError("Native full-head mass inconsistent")
    projected=[0.0]*(student_width+1)
    inv=1/raw
    for i,p in enumerate(vals):
        projected[mapping[i]]+=p*inv
    if projected[1]!=0 or abs(math.fsum(projected)-1)>1e-8:
        raise ValueError("Student PAD1 or full-vector mass violation")
    high=sorted((v for i,v in enumerate(projected[:-1]) if i!=1),reverse=True)
    return {
        "native_width":width,"target_width":student_width,
        "raw_native_mass":raw,"projected_mass":math.fsum(projected),
        "source_rounding_error":abs(raw-1),
        "Ultra_EOS0_mass":projected[0],
        "Ultra_PAD1_mass":projected[1],
        "explicit_residual_mass":projected[-1],
        "top32_after_full_projection":math.fsum(high[:32]),
        "full_248k_tail_retained":width==QWEN_NATIVE_WIDTH,
        "canonical_multitoken_completion_proven":False
    }


def run_bounded(*,requests:Sequence[dict],mapping:Sequence[int],
                session_factory:Callable[[int],AbstractContextManager],
                output:Path,source_map_sha256:str,model_sha256:str,
                max_rows_per_session:int=4,
                width:int=QWEN_NATIVE_WIDTH,
                student_width:int=ULTRA_WIDTH,
                answer_end_id:int=QWEN_ASSISTANT_EOS):
    if not 1<=max_rows_per_session<=8:
        raise ValueError("Server lifecycle limit must be 1-8 rows")
    if not requests or len(requests)>1024:
        raise ValueError("Bounded, nonempty scoring request panel required")
    if len(source_map_sha256)!=64 or len(model_sha256)!=64:
        raise ValueError("Original weight and map SHA required")
    for idx,req in enumerate(requests):
        if req.get("row_index")!=idx or req.get("source_role") not in ("synthetic","train_scoring_only"):
            raise ValueError("Ordered permitted source rows only")
        for key in ("prompt_sha256","source_sha256"):
            s=req.get(key)
            if not isinstance(s,str) or len(s)!=64 or any(ch not in "0123456789abcdef" for ch in s):
                raise ValueError("Source and prompt must be separately SHA-pinned")
    if len({x["source_sha256"] for x in requests})!=len(requests):
        raise ValueError("Duplicate source row identities")
    validate_map(mapping,width,student_width,answer_end_id)
    if output.exists():
        raise FileExistsError("Create-only: preserve prior failed or accepted runs")
    old=os.umask(0o077)
    try:
        output.mkdir(parents=True,mode=0o700)
    finally:os.umask(old)
    partial=output/"PARTIAL_ROWS.jsonl"
    accepted=output/"ACCEPTED_FULL_BATCH.json"
    failed=output/"FAILED_UNACCEPTED.json"
    count=0
    cycles=0
    try:
        with partial.open("x",encoding="utf8") as f:
            for start in range(0,len(requests),max_rows_per_session):
                group=requests[start:start+max_rows_per_session]
                with session_factory(cycles) as invoke:
                    for request in group:
                        rec=normalize_response(invoke(request),mapping,
                            width=width,student_width=student_width,
                            answer_end_id=answer_end_id)
                        record={
                            "row_index":request["row_index"],
                            "source_sha256":request["source_sha256"],
                            "prompt_sha256":request["prompt_sha256"],
                            "source_role":request["source_role"],
                            "server_cycle":cycles,"full_head":rec}
                        f.write(json.dumps(record,sort_keys=True,allow_nan=False)+"\n")
                        f.flush();os.fsync(f.fileno())
                        count+=1
                cycles+=1
        rows=[json.loads(s) for s in partial.read_text(encoding="utf8").splitlines() if s.strip()]
        if len(rows)!=len(requests) or any(r["row_index"]!=i for i,r in enumerate(rows)):
            raise ValueError("Source panel not fully accepted exactly once")
        summary={
            "schema":"qwen38-native-fullhead-bounded-transport-v1",
            "count":count,"expected_rows":len(requests),
            "model_sha256":model_sha256,
            "source_map_sha256":source_map_sha256,
            "server_cycles":cycles,
            "max_rows_per_server":max_rows_per_session,
            "native_full_logits_width":width,
            "source_rows_sha256":sha(partial),
            "Qwen_original_answer_EOS":answer_end_id,
            "source_role":"SCORING_ONLY_NOT_STUDENT_TRAINING",
            "no_supervisor_or_GPU_capability_in_this_module":True}
        with accepted.open("x",encoding="utf8") as f:
            json.dump(summary,f,sort_keys=True,indent=2);f.write("\n")
        if json.loads(accepted.read_text(encoding="utf8"))!=summary:
            raise IOError("Accepted report readback mismatch")
        return summary
    except Exception as e:
        report={"schema":"qwen38-unaccepted-partial-v1",
                "expected_rows":len(requests),"complete_rows":count,
                "completed_cycles":cycles,"exception_type":type(e).__name__,
                "partial_sha256":sha(partial) if partial.exists() else None,
                "accepted":False}
        with failed.open("x",encoding="utf8") as f:
            json.dump(report,f,sort_keys=True,indent=2);f.write("\n")
        if accepted.exists():
            raise RuntimeError("Failed result has accepted marker") from e
        raise
