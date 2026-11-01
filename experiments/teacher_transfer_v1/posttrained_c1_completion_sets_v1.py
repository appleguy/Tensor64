#!/usr/bin/env python3
"""C1 gold-token-conditioned byte-compatible completion-set pilot (CPU).

Concept: at a student boundary strictly *inside* the tokenized teacher's
current answer token, the native teacher's NEXT token probability is not
directly available. A *gold teacher token's remaining bytes* define a
student-next-token event set compatible with that partial emission.

This explores Event-Set Completion Distillation (Liu et al. 2026), but is
NOT its exact algorithm nor a teacher-probability-distribution KD target.
The teacher's gold-token path is supplied by approved source text. We do
not infer a posterior over teacher prefix events. The unions include
one-step completions and partial progress; record both separately.
No model, new corpus, source split rewrite, GPU, or training.
"""
from __future__ import annotations
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import struct
from typing import Any

from tokenizers import Tokenizer
from transformers import AutoTokenizer

import posttrained_c1_scoring_requests_v1 as src
import instruction_posttrained_tokenizer_audit_v1 as pins

SCHEMA="t64-c1-native-token-gold-byte-compatibility-set-v1"


def bytes_vocab(obj:dict)->list[bytes|None]:
    decoder=pins.byte.bytelevel_decoder()
    vocab=[None]*16384
    specials={int(a["id"]) for a in obj["added_tokens"]}
    for piece,i in obj["model"]["vocab"].items():
        if i in specials:continue
        vocab[i]=bytes(decoder[ch] for ch in piece)
        if not vocab[i]:raise ValueError("invalid empty Ultra token piece")
    if set(specials)!={0,1} or sum(v is not None for v in vocab)!=16382:
        raise ValueError("student ordinary token byte shape wrong")
    return vocab


def compatible_set(remaining:bytes,student_vocab:list[bytes|None]):
    if not remaining:
        raise ValueError("must be strictly inside original teacher token")
    # The completion subset is the source paper's next-byte event; tokens
    # that only partially advance are separately identified, because they
    # cannot be assumed to complete the teacher token in one step.
    complete=[]
    progress=[]
    for i,piece in enumerate(student_vocab):
        if piece is None:continue
        if piece.startswith(remaining):
            complete.append(i)
        elif remaining.startswith(piece):
            progress.append(i)
    if len(complete)==0 and len(progress)==0:
        raise ValueError("source teacher remaining bytes not representable by Ultra")
    if 0 in complete+progress or 1 in complete+progress:
        raise ValueError("ordinary completion set includes Ultra EOS/PAD")
    return complete,progress


def compute(c1:Path,teacher_root:Path,kind:str):
    source_proof,records,spans,all_ids,all_flags=src.checked_input(c1)
    pin=pins.PINS[kind]
    model_dir=teacher_root/kind
    if (src.sha_file(model_dir/"tokenizer.json")!=pin["sha"] or
        src.sha_file(model_dir/"chat_template.jinja")!=pin["template_sha"]):
        raise ValueError("post-trained source tokenizer/template identity changed")
    teacher=AutoTokenizer.from_pretrained(model_dir,local_files_only=True)
    teacher_json=json.loads((model_dir/"tokenizer.json").read_text())
    student_json=json.loads((c1/"tokenizer.json").read_text())
    student_vocab=bytes_vocab(student_json)
    student=Tokenizer.from_file(str(c1/"tokenizer.json"))
    output=[]
    counters=Counter()
    by_family=defaultdict(Counter)
    for row,span in zip(records,spans):
        msgs=row["student_visible_messages"]
        family=row["source_family"]
        for j,(msg,segment) in enumerate(zip(msgs,span["role_segments"])):
            if msg["role"]!="assistant":continue
            answer=msg["content"].encode("utf8")
            prefix,body,mode,eot=src.native_turn(
                teacher,teacher_json,msgs,j,kind)
            teacher_pieces=src.source_token_bytes(teacher_json,body)
            teacher_spans=src.byte_starts(teacher_pieces,answer)
            teacher_endpoints={end for _,end in teacher_spans}
            st_begin=span["start"]+segment["content_start"]
            st_end=span["start"]+segment["end"]
            target_ids=list(all_ids[st_begin:st_end])
            student_pieces=src.source_token_bytes(student_json,target_ids)
            student_spans=src.byte_starts(student_pieces,answer+b"\n")
            if target_ids!=student.encode(msg["content"]+"\n",add_special_tokens=False).ids:
                raise ValueError("source C1 student piece has changed")
            for k,((start,end),gold) in enumerate(zip(student_spans,target_ids)):
                if end>len(answer):
                    counters["newline_or_cross_boundary"]+=1
                    continue
                if start in teacher_endpoints or start==0:
                    counters["ordinary_prefix_aligned"]+=1
                    continue
                if not src.valid_utf8_prefix(answer[:start]):
                    counters["student_not_utf8_boundary"]+=1
                    continue
                found=[(q,a,b) for q,(a,b) in enumerate(teacher_spans)
                       if a<start<b]
                if len(found)!=1:
                    raise ValueError("unaligned student prefix not strictly inside a teacher piece")
                tpos,tfirst,tlast=found[0]
                remaining=answer[start:tlast]
                if not remaining or remaining!=teacher_pieces[tpos][start-tfirst:]:
                    raise ValueError("teacher remaining gold token bytes mismatch")
                full,progress=compatible_set(remaining,student_vocab)
                union=sorted(set(full)|set(progress))
                if gold not in union:
                    raise ValueError("gold Ultra source token missing from compatible set")
                target_kind="complete_one_step" if gold in full else "partial_progress"
                output.append({
                    "record_id":row["record_id"],
                    "record_lineage_sha256":row["lineage_sha256"],
                    "source_family":family,
                    "source_role":"train",
                    "accepted_for_student_training":False,
                    "teacher":kind,
                    "student_absolute_global_position":st_begin+k,
                    "student_ordinary_gold_id":gold,
                    "student_prefix_offset_in_answer_bytes":start,
                    "teacher_gold_piece_ordinal":tpos,
                    "teacher_prefix_bytes_sha256":src.sha_bytes(answer[:start]),
                    "teacher_gold_piece_sha256":src.sha_bytes(teacher_pieces[tpos]),
                    "teacher_remaining_bytes_sha256":src.sha_bytes(remaining),
                    "teacher_remaining_length_bytes":len(remaining),
                    "completion_ids":full,
                    "progress_only_ids":progress,
                    "compatible_union_size":len(union),
                    "observed_gold_kind":target_kind,
                    "requires_teacher_conditional_probability":True,
                    "is_exact_cross_tokenizer_KL":False,
                })
                counters["unaligned_compatible_targets"]+=1
                counters[target_kind]+=1
                by_family[family][target_kind]+=1
                by_family[family]["unaligned"]+=1
                counters["completion_set_size_sum"]+=len(full)
                counters["progress_set_size_sum"]+=len(progress)
                counters["compatible_union_size_sum"]+=len(union)
    counters["source_records"]=len(records)
    counters["student_supervised_positions"]=source_proof["assistant_target_positions"]
    counters["total_student_content_plus_newline"]=(
        counters["ordinary_prefix_aligned"]+
        counters["unaligned_compatible_targets"]+
        counters["student_not_utf8_boundary"]+
        counters["newline_or_cross_boundary"])
    if counters["source_records"]!=21 or (
       counters["total_student_content_plus_newline"]!=712):
        raise ValueError("C1 source coverage incorrect or changed")
    if len(set(x["student_absolute_global_position"] for x in output))!=len(output):
        raise ValueError("duplicate student unaligned target")
    return output,dict(counters),{k:dict(v) for k,v in by_family.items()}


def build(c1:Path,models:Path,kind:str,out:Path):
    if out.exists() or out.is_symlink():raise FileExistsError("completion output must be create-only")
    rows,counts,families=compute(c1,models,kind)
    pinspec=pins.PINS[kind]
    blob=b"".join(src.json_line(r) for r in rows)
    manifest={
        "schema":SCHEMA,"evidence":"HOST_CPU_GOLD_TEACHER_TOKEN_PATH_NO_NATIVE_MODEL_PROBABILITIES",
        "C1_immutable_source_manifest_sha256":src.EXPECTED_C1_SHA,
        "source_teacher":pinspec["repo"],"source_teacher_revision":pinspec["rev"],
        "source_teacher_tokenizer_sha256":pinspec["sha"],
        "source_teacher_template_sha256":pinspec["template_sha"],
        "student_tokenizer_sha256":pins.STUDENT_SHA,
        "source_role":"train", "scoring_source_scoped":True,
        "student_training_approved":False,
        "teacher_conditional_distribution_measured":False,
        "full_teacher_logit_scored":False,
        "rows_sha256":src.sha_bytes(blob),
        "rows_count":len(rows),
        "statistics":counts,
        "by_family":families,
        "method":"gold teacher-token remainder -> Ultra ordinary one-step completion + partial compatible progress sets",
        "limitations":[
          "No teacher distribution over gold and non-gold continuation branches",
          "Not the ESCD paper's exact method and not an exact next-Ultra-token distribution",
          "Multiple compatible candidates form a set; do not assign equal per-token probabilities",
          "Student-only prefixes and teacher native role formats have distinct conditioning",
          "C1 source data is for scoped teacher scoring, not approved for production student training"
        ]
    }
    out.mkdir(mode=0o700,parents=True,exist_ok=False)
    with (out/"COMPATIBLE_SETS.jsonl").open("xb") as f:f.write(blob)
    raw=(json.dumps(manifest,sort_keys=True,indent=2)+"\n").encode()
    with (out/"MANIFEST.json").open("xb") as f:f.write(raw)
    if src.sha_file(out/"COMPATIBLE_SETS.jsonl")!=manifest["rows_sha256"]:
        raise IOError("completion set byte readback corruption")
    if json.loads((out/"MANIFEST.json").read_text())!=manifest:
        raise IOError("completion set manifest readback failed")
    print(json.dumps({"model":kind,"manifest_sha256":src.sha_file(out/"MANIFEST.json"),
                      "rows_sha256":manifest["rows_sha256"],
                      "statistics":counts,"by_family":families},indent=2))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--c1",type=Path,required=True)
    ap.add_argument("--models",type=Path,required=True)
    ap.add_argument("--kind",choices=sorted(pins.PINS),required=True)
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args()
    build(a.c1,a.models,a.kind,a.out)


if __name__=="__main__":
    main()
