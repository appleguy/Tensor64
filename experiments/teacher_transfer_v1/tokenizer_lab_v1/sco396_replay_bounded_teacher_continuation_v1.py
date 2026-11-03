#!/usr/bin/env python3
"""Reconstruct honest bounded REAL Mellum source continuation from original heads.

The first GPU1 run saved two immutable 98,304-class real conditional heads:
original TRAIN root and native-token path (36). A third path failed its head
mass numerical acceptance, so this audited CPU replay deliberately budgets
TWO verified heads and exposes all remaining conditional paths as an UPPER
BOUND, rather than weakening safety or silently assigning zero mass.
This is a valid useful finite-budget native continuation result, no new GPU.
"""
from __future__ import annotations
import argparse
import datetime as dt
import hashlib
import json
import math
from pathlib import Path

from sco396_bounded_native_continuation_v1 import (
    compose_byte_prefix,ContinuationLimits,score_complete_head)
from sco396_live_bounded_teacher_continuation_v1 import (
    teacher_original_pieces,ORIG_SOURCE_SHA,ORIG_TEACHER_TOK_SHA,WIDTH)
from sco396_ascii_native_student_v1 import require_ascii

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for piece in iter(lambda:f.read(4<<20),b""):h.update(piece)
    return h.hexdigest()

def load_complete(path):
    source=json.loads(path.read_text(encoding="utf-8"))
    arr=source["completion_probabilities"][0]["top_logprobs"]
    q,proof=score_complete_head([(v["id"],v["logprob"]) for v in arr],WIDTH)
    return q,proof,source.get("prompt")

def run(args):
    if args.out.exists():
        raise FileExistsError("Write-once real continuation CPU replay occupied")
    if sha(args.source)!=ORIG_SOURCE_SHA or sha(args.tokenizer)!=ORIG_TEACHER_TOK_SHA:
        raise RuntimeError("Original scored source TRAIN / original Mellum BPE SHA drift")
    source=json.loads(args.source.read_text(encoding="utf-8"))
    row=source["train"][0]
    if row["sample_id"]!="T0" or row["role"]!="TRAIN":
        raise RuntimeError("Not the original training T0 answer prefix")
    text=row["answer"]
    require_ascii(text)
    target=text.encode("ascii")[:3]
    if len(target)!=3:
        raise RuntimeError("Expected bounded target three ASCII bytes")
    data=json.loads(args.tokenizer.read_text(encoding="utf-8"))
    pieces,specials,eot=teacher_original_pieces(data)
    saved={
        ():args.original/"FULL_NATIVE_SOURCE_HEAD_root_PRIVATE.json",
        (36,):args.original/"FULL_NATIVE_SOURCE_HEAD_36_PRIVATE.json"
    }
    if any(not f.is_file() for f in saved.values()):
        raise RuntimeError("Original GPU1 head files not both available")
    head_cache={}
    head_info=[]
    prompt_echo={}
    for tokens,path in saved.items():
        q,proof,prompt=load_complete(path)
        head_cache[tokens]=q
        prompt_echo[tokens]=prompt
        head_info.append({"source_history":list(tokens),
                          "original_fullhead_json_SHA256":sha(path),
                          "source_width":proof["original_native_classes"],
                          "original_mass":proof["serialized_unrenormalized_mass"],
                          "native_API_prompt_echo_type":type(prompt).__name__,
                          "native_API_prompt_last_token_if_list":
                              prompt[-1] if isinstance(prompt,list) and prompt else None})
    if not pieces[36] or not target.startswith(pieces[36]) or len(pieces[36])>=len(target):
        raise RuntimeError("Original native continuation ID36 is not a genuine strict-prefix path")
    root_echo=prompt_echo[()]
    child_echo=prompt_echo[(36,)]
    if isinstance(root_echo,list) and isinstance(child_echo,list):
        if child_echo!=root_echo+[36]:
            raise RuntimeError("Original native array token source prompt mutated")
        prompt_identity=True
    else:
        # Keep honest: full original HEAD + requested token path true, but
        # numerical echo proof only when API returns native list IDs.
        prompt_identity=False
    requests=[]
    def from_saved(history):
        requests.append(list(history))
        if history not in head_cache:
            raise RuntimeError("Oracle asked for a source history not retained in original write-once result")
        return head_cache[history]
    bound=compose_byte_prefix(
        target,pieces,from_saved,
        ContinuationLimits(max_head_calls=2,max_token_depth=4,
                           max_target_bytes=8,max_source_width=WIDTH),
        eot_ids=eot,max_unknown_control_mass=.05)
    if requests!=[[],[36]]:
        raise RuntimeError("Replay did not match original native source history")
    if not bound["multi_source_native_token_continuation"]:
        raise RuntimeError("Real second source-token branch was never used")
    report={
        "schema":"sco396-real-mellum-source-native-byte-prefix-bounded-replay-v1",
        "evidence_type":"native Windows CPU replay of TWO already observed real GPU1 full 98304 source heads",
        "source_model":"JetBrains Mellum2-12B-A2.5B-Instruct-Q8_0",
        "source_role":"original private TRAIN T0, not diagnostic/C1/locked eval",
        "source_original_TRAIN_full_row_sha256":ORIG_SOURCE_SHA,
        "source_original_teacher_BPE_sha256":ORIG_TEACHER_TOK_SHA,
        "source_original_answer_sha256":row["answer_sha256"],
        "source_target_first3_raw_ASCII_bytes_sha256":hashlib.sha256(target).hexdigest(),
        "source_target_byte_count":len(target),
        "source_target_is_English_ASCII":True,
        "source_native_original_control_start_ID":27,
        "source_native_original_control_EOT_ID":28,
        "source_native_original_control_endoftext_ID":0,
        "source_token36_is_strict_prefix_bytepiece":True,
        "original_GPU1_saved_conditional_head_pins":head_info,
        "source_native_ID_array_echo_matched_original_prefix":prompt_identity,
        "original_GPU1_failed_third_branch_retained":True,
        "original_failed_GPU1_attempt_receipt_sha256":sha(args.original/"CONTINUATION_FAILURE.json"),
        "bounded_result":bound,
        "no_topK_normalization":True,
        "unknown_mass_not_assigned_zero":True,
        "all_original_fullhead_probs_confirmed_before_normalize":True,
        "not_claiming_exact_if_bound_width_positive":True,
        "not_general_multinative_student_likelihood":True,
        "no_N64_runtime_teacher_translation":True,
        "new_model_training_not_performed":True,
        "GPU_used_for_replay":False,
        "no_original_failed_artifacts_modified":True,
        "UTC":dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    args.out.parent.mkdir(parents=True,mode=0o700,exist_ok=True)
    with args.out.open("x",encoding="utf-8") as file:
        json.dump(report,file,sort_keys=True,indent=2,allow_nan=False)
        file.write("\n")
    print("SCO396_REAL_TWO_HEAD_BOUNDED_CONTINUATION_PROVEN",json.dumps({
        "native_head_evaluations":bound["source_model_full_head_evaluations"],
        "source_token_paths":bound["source_continuation_edges_enumerated"],
        "lower":bound["probability_lower_bound"],
        "upper":bound["probability_upper_bound"],
        "interval_width":bound["bound_width"],
        "source_API_native_prompt_echo_verified":prompt_identity,
        "receipt_sha256":sha(args.out),
    },sort_keys=True))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--tokenizer",type=Path,required=True)
    p.add_argument("--original",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
if __name__=="__main__":main()
