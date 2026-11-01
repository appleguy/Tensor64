#!/usr/bin/env python3
"""Compile scoped C1 source-reviewed Ultra16K records into *native* teacher score requests.

Produces exact T64RQ002 requests for the existing native llama.cpp scorer and a
source-hash-bound row index; never calls teacher weights or marks a training shard.
Strict byte-prefix identity at each assistant answer token is required. Ultra's
synthetic content newline and final EOS are NOT equivalent to native chat EOT.
Build is create-only in private storage; input manifest and all files rehashed.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import struct
import sys
from typing import Any

from tokenizers import Tokenizer
from transformers import AutoTokenizer

import instruction_posttrained_tokenizer_audit_v1 as pinned
import instruction_posttrained_firstbyte_kd_v1 as byte_kd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO/"experiments/convention_curriculum_v1"))
from verify_curated_native_v1 import check as verify_c1

EXPECTED_C1_SHA = "cff97d4a5053119befe47723db1f87966ae1aaac53777fe01a864086f6d57708"
SCHEMA = "tensor64-posttrained-c1-native-score-requests-v1"
RQMAGIC = b"T64RQ002"
ROW_SIZE = struct.calcsize("<IIiI")


def sha_bytes(b:bytes)->str:
    return hashlib.sha256(b).hexdigest()

def sha_file(path:Path)->str:
    return pinned.digest(path)

def jsonl(path:Path)->list[dict[str,Any]]:
    return [json.loads(s) for s in path.read_text(encoding="utf8").splitlines() if s.strip()]

def json_line(row:dict)->bytes:
    return (json.dumps(row,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False)+"\n").encode("utf8")

def source_token_bytes(tokenizer_json:dict,token_ids:list[int],*,no_special:bool=True)->list[bytes]:
    vocab = tokenizer_json["model"]["vocab"]
    inverted = {int(i):p for p,i in vocab.items()}
    added = {int(x["id"]) for x in tokenizer_json["added_tokens"]}
    decoder = pinned.byte.bytelevel_decoder()
    out = []
    for i in token_ids:
        if i in added and no_special:
            raise ValueError("native special token inside visible answer")
        piece = inverted.get(i)
        if piece is None or i in added:
            raise ValueError("token has no ordinary ByteLevel mapping")
        try:
            raw=bytes(decoder[c] for c in piece)
        except KeyError as exc:
            raise ValueError("token uses unexpected bytes") from exc
        if not raw:
            raise ValueError("empty byte piece")
        out.append(raw)
    return out

def byte_starts(chunks:list[bytes],original:bytes)->list[tuple[int,int]]:
    spans=[]
    start=0
    for b in chunks:
        spans.append((start,start+len(b)))
        start+=len(b)
    if b"".join(chunks)!=original or start!=len(original):
        raise ValueError("token decoded-byte stream differs from source text")
    return spans

def valid_utf8_prefix(b:bytes)->bool:
    try:b.decode("utf-8","strict");return True
    except UnicodeDecodeError:return False

def native_turn(tokenizer,teacher_tok_json:dict,messages:list[dict],j:int,kind:str):
    pin = pinned.PINS[kind]
    kwargs = pin["template_kwargs"]
    history = messages[:j]
    answer = messages[j]["content"]
    if j and messages[j-1]["role"]!="user":
        raise ValueError("assistant continuation without preceding user is outside this version")
    if history:
        prefix = tokenizer.apply_chat_template(history,tokenize=True,
                     add_generation_prompt=True,**kwargs)["input_ids"]
        policy = "official_add_generation_prompt"
    else:
        # Prose/fiction authoring has no user. The official HF template needs a
        # message to render at all. Render EMPTY assistant under the SAME native
        # template, remove its EOT+footer, then verify ID-prefix with actual answer.
        blank = tokenizer.apply_chat_template(
                    [{"role":"assistant","content":""}],
                    tokenize=False,add_generation_prompt=False,**kwargs)
        if not blank.endswith("<|im_end|>\n"):
            raise ValueError("assistant-only blank native template footer changed")
        prefix_str = blank[:-len("<|im_end|>\n")]
        prefix = tokenizer.encode(prefix_str,add_special_tokens=False)
        policy = "official_assistant_only_blank_template_prefix"
    full = tokenizer.apply_chat_template(
        messages[:j+1],tokenize=True,add_generation_prompt=False,**kwargs)["input_ids"]
    if not prefix or len(prefix)>=len(full) or full[:len(prefix)]!=prefix:
        raise ValueError("native assistant prefix not actual full-turn token prefix")
    suffix=full[len(prefix):]
    eot=pin["eos_id"]
    if suffix.count(eot)!=1:
        raise ValueError("native answer contains unexpected/missing EOT")
    end=suffix.index(eot)
    if end<=0:
        raise ValueError("native answer empty")
    body=suffix[:end]
    # Native template has exactly one ordinary LF after the closing special.
    footer = suffix[end+1:]
    if not footer or tokenizer.decode(footer,skip_special_tokens=False,
              clean_up_tokenization_spaces=False) != "\n":
        raise ValueError("native post-EOT footer changed")
    chunks=source_token_bytes(teacher_tok_json,body)
    byte_starts(chunks,answer.encode("utf-8"))
    return prefix,body,policy,eot

def checked_input(c1:Path):
    result=verify_c1(c1)
    if result["manifest_sha256"]!=EXPECTED_C1_SHA:
        raise ValueError("C1 immutable input manifest changed")
    manifest=json.loads((c1/"ULTRA16K_TRAIN_EXPORT_v1.json").read_text())
    if (manifest["teacher_logits_present"] is not False or
        manifest["production_training_ready"] is not False or
        manifest["teacher_scoring_inputs_qualified_scoped"] is not True):
        raise ValueError("C1 source qualification contract changed")
    if sha_file(c1/"tokenizer.json")!=pinned.STUDENT_SHA:
        raise ValueError("current native Ultra tokenizer changed")
    rows=jsonl(c1/"TEACHER_SCORING_INPUTS_v1.jsonl")
    spans=jsonl(c1/"train_ultra.doc_spans.jsonl")
    raw=(c1/"train_ultra.bin").read_bytes()
    student_ids=struct.unpack("<"+"H"*(len(raw)//2),raw)
    flags=(c1/"train_ultra.assistant_mask.bin").read_bytes()
    if not len(student_ids)==len(flags)==1266 or len(rows)!=len(spans)==21:
        raise ValueError("C1 unexpected scope")
    return result,rows,spans,student_ids,flags

def compile_model(c1:Path,model_root:Path,kind:str):
    pin=pinned.PINS[kind]
    model_dir=model_root/kind
    if sha_file(model_dir/"tokenizer.json")!=pin["sha"] or sha_file(
            model_dir/"chat_template.jinja")!=pin["template_sha"]:
        raise ValueError("post-trained model pin drift")
    tjson=json.loads((model_dir/"tokenizer.json").read_text())
    teacher=AutoTokenizer.from_pretrained(model_dir,local_files_only=True)
    if teacher.eos_token_id!=pin["eos_id"]:
        raise ValueError("official chat EOT drift")
    c1receipt, rows, spans, ids, flags=checked_input(c1)
    student=Tokenizer.from_file(str(c1/"tokenizer.json"))
    student_json=json.loads((c1/"tokenizer.json").read_text())
    reqs=[]
    meta=[]
    counters=Counter()
    seen=set()
    for row,span in zip(rows,spans):
        rid=row["record_id"]
        messages=row["student_visible_messages"]
        if (not row["accepted_for_teacher_scoring"] or row["accepted_for_training"] or
            row["role"]!="train" or row["student_tokenizer_sha256"]!=pinned.STUDENT_SHA or
            row["source_global_disjointness_certified"] or
            any(m["role"] not in ("user","assistant") for m in messages)):
            raise ValueError("illegal scoring promotion or foreign role")
        if rid in seen or rid!=span["record_id"] or len(messages)!=len(span["role_segments"]):
            raise ValueError("source ID or role segment mismatch")
        seen.add(rid)
        if messages[-1]["role"]!="assistant" or row["canonical_answer"]!=messages[-1]["content"]:
            raise ValueError("final canonical assistant answer changed")
        if row["eos_policy"]!={"token_id":0,"included_in_loss":True,"after_last_assistant":True}:
            raise ValueError("EOS contract changed")
        for j,(m,segment) in enumerate(zip(messages,span["role_segments"])):
            if m["role"]!=segment["role"]:
                raise ValueError("role segment and visible message mismatch")
            global_start=span["start"]+segment["content_start"]
            global_end=span["start"]+segment["end"]
            content_ids=list(ids[global_start:global_end])
            expected_ids=student.encode(m["content"]+"\n",add_special_tokens=False).ids
            if content_ids!=expected_ids:
                raise ValueError("native student content IDs differ from C1 source")
            if bytes(flags[global_start:global_end])!=bytes(
                       [1 if m["role"]=="assistant" else 0]*len(content_ids)):
                raise ValueError("native loss mask differs from C1")
            if m["role"]!="assistant":
                continue
            answer=m["content"].encode("utf8")
            prefix, body, policy, eot = native_turn(teacher,tjson,messages,j,kind)
            teacher_chunks=source_token_bytes(tjson,body)
            teacher_spans=byte_starts(teacher_chunks,answer)
            stud_chunks=source_token_bytes(student_json,content_ids)
            byte_starts(stud_chunks,answer+b"\n")
            teacher_consumed={0:0}
            for k,(_,end) in enumerate(teacher_spans):
                if end in teacher_consumed:
                    raise ValueError("repeated teacher byte position")
                teacher_consumed[end]=k+1
            request_id=rid+f"::assistant{j}"
            if len(request_id.encode())>4096:
                raise ValueError("sample ID too long")
            prompt=list(prefix)+list(body)
            if not prompt or len(prompt)>2048:
                raise ValueError("teacher scoring context too large")
            target_rows=[]
            audit_rows=[]
            count_valid=count_nonutf8=count_unaligned=count_serialization=0
            for k,(first,last) in enumerate(byte_starts(stud_chunks,answer+b"\n")):
                abs_stpos=global_start+k
                if last>len(answer):
                    count_serialization+=1
                    continue
                if first not in teacher_consumed:
                    count_unaligned+=1
                    continue
                if not valid_utf8_prefix(answer[:first]):
                    count_nonutf8+=1
                    continue
                consumed=teacher_consumed[first]
                ordinal=len(prefix)+consumed-1
                gold=body[consumed]
                if ordinal<0 or ordinal>=len(prompt):
                    raise ValueError("teacher logits index out of range")
                if not 0<=gold<pin["output_width"]:
                    raise ValueError("teacher gold ID invalid")
                target_rows.append((ordinal,abs_stpos,gold,content_ids[k]))
                audit_rows.append({
                    "student_position":abs_stpos,"teacher_logits_index":ordinal,
                    "source_native_gold_id":gold, "student_native_gold_id":content_ids[k],
                    "assistant_byte_prefix_sha256":sha_bytes(answer[:first]),
                    "assistant_byte_prefix_length":first,
                    "source_visible_byte_prefix_verified":True,"loss_family":"first_byte",
                    "scoring_eligible":True,
                })
                count_valid+=1
            # Native EOT after content is a diagnostic: student EOS comes after
            # student newline and the two contexts are not byte-prefix identical.
            # Score the teacher EOT logp but never feed it to byte-level KD.
            if j==len(messages)-1:
                abs_st_eos=span["end"]-1
                if ids[abs_st_eos]!=0 or flags[abs_st_eos]!=1:
                    raise ValueError("student EOS/assistant mask changed")
                target_rows.append((len(prompt)-1,abs_st_eos,eot,0))
                audit_rows.append({
                    "student_position":abs_st_eos,
                    "teacher_logits_index":len(prompt)-1,
                    "source_native_gold_id":eot,"student_native_gold_id":0,
                    "assistant_byte_prefix_sha256":sha_bytes(answer),
                    "assistant_byte_prefix_length":len(answer),
                    "source_visible_byte_prefix_verified":False,
                    "loss_family":"terminal_diagnostic_ONLY_not_KD",
                    "scoring_eligible":False,
                })
                counters["terminal_diagnostics"]+=1
            if target_rows:
                if len(set(x[0] for x in target_rows))!=len(target_rows) or (
                    target_rows!=sorted(target_rows,key=lambda x:x[0])):
                    raise ValueError("teacher logits positions duplicate or out of order")
                reqs.append((request_id,prompt,target_rows))
                meta.append({
                    "sample_id":request_id,"record_id":rid,"turn_index":j,
                    "record_lineage_sha256":row["lineage_sha256"],
                    "candidate_sha256":row["candidate_sha256"],
                    "source_family":row["source_family"],"fact_cluster":row["fact_cluster"],
                    "review_receipt_sha256":row["review_receipt_sha256"],
                    "source_sha256":row["source_sha256"],
                    "assistant_content_sha256":sha_bytes(answer),
                    "teacher_template_prefix_id_sha256":sha_bytes(struct.pack("<"+"I"*len(prefix),*prefix)),
                    "native_generation_prefix_policy":policy,
                    "teacher_context_sha256":sha_bytes(struct.pack("<"+"I"*len(prompt),*prompt)),
                    "teacher_context_tokens":len(prompt),
                    "teacher_visible_messages_count":j,
                    "original_student_supervised_content_tokens":segment["assistant_target_tokens"],
                    "kd_qualified_target_positions":count_valid,
                    "dropped_unaligned":count_unaligned,
                    "dropped_nonutf8_boundary":count_nonutf8,
                    "dropped_student_newline_or_boundary_spanning":count_serialization,
                    "row_receipts":audit_rows,
                    "record_source_global_disjointness_certified":False,
                    "accepted_for_scoring":True,"accepted_for_student_training":False,
                })
            counters["teacher_assistant_turns"]+=1
            counters["actual_byte_targets"]+=count_valid
            counters["unaligned"]+=count_unaligned
            counters["non_utf8_byte_boundary"]+=count_nonutf8
            counters["student_suffix_newline_or_crossing"]+=count_serialization
            counters["native_answer_tokens"]+=len(body)
            counters["student_answer_plus_newline_tokens"]+=len(content_ids)
            counters["teacher_context_token_feed"]+=len(prompt)
    if len(seen)!=21:
        raise ValueError("not all C1 rows processed")
    if len(reqs)!=26:
        raise ValueError("unexpected assistant turns")
    if sum(len(r[2]) for r in reqs)!=sum(len(x["row_receipts"]) for x in meta):
        raise ValueError("request/index rows differ")
    counters["scorer_requests"]=len(reqs)
    counters["source_records"]=len(rows)
    counters["student_supervised_positions"]=sum(flags)
    counters["teacher_scorer_rows_including_terminal"]=sum(len(r[2]) for r in reqs)
    return reqs,meta,dict(counters)

def encode_requests(reqs):
    out=bytearray(RQMAGIC+struct.pack("<II",2,len(reqs)))
    for sample_id,prompt,rows in reqs:
        name=sample_id.encode("ascii")
        out.extend(struct.pack("<III",len(name),len(prompt),len(rows)))
        out.extend(name)
        out.extend(struct.pack("<"+"i"*len(prompt),*prompt))
        for p,st,gold,stid in rows:
            out.extend(struct.pack("<IIiI",p,st,gold,stid))
    return bytes(out)

def readback_requests(blob:bytes):
    mv=memoryview(blob)
    cursor=0
    def take(n):
        nonlocal cursor
        if n<0 or cursor+n>len(mv):raise ValueError("truncated T64RQ002")
        chunk=mv[cursor:cursor+n];cursor+=n;return chunk
    if bytes(take(8))!=RQMAGIC:raise ValueError("bad T64RQ002 magic")
    v,n=struct.unpack("<II",take(8))
    if v!=2 or not 0<n<=100000:raise ValueError("bad version/record count")
    out=[]
    for _ in range(n):
        size,n_prompt,n_row=struct.unpack("<III",take(12))
        if not 0<size<=4096 or not 0<n_row<=n_prompt<=100000:
            raise ValueError("bad request geometry")
        name=bytes(take(size)).decode("ascii")
        prompt=list(struct.unpack("<"+"i"*n_prompt,take(4*n_prompt)))
        rows=[struct.unpack("<IIiI",take(ROW_SIZE)) for _ in range(n_row)]
        if len({r[0] for r in rows})!=len(rows) or rows!=sorted(rows):
            raise ValueError("invalid/unsorted row")
        if any(p>=len(prompt) or gold<0 for p,st,gold,stid in rows):
            raise ValueError("invalid row native position")
        out.append((name,prompt,rows))
    if cursor!=len(mv):raise ValueError("trailing T64RQ002 bytes")
    return out

def build(c1:Path,models:Path,kind:str,out:Path):
    if out.exists() or out.is_symlink():
        raise FileExistsError("create-only C1 scorer output")
    reqs,meta,counts=compile_model(c1,models,kind)
    raw=encode_requests(reqs)
    if readback_requests(raw)!=reqs:
        raise AssertionError("C++ request ABI independent readback failed")
    content=b"".join(json_line(x) for x in meta)
    pin=pinned.PINS[kind]
    result={
        "schema":SCHEMA,"evidence":"HOST_CPU_VERIFIED_C1_SCORER_REQUEST_ONLY_NOT_LOGITS",
        "C1_input_manifest_sha256":EXPECTED_C1_SHA,
        "C1_teacher_scoring_role":"train_SCOPED_only_not_global_eval_certification",
        "student_tokenizer_sha256":pinned.STUDENT_SHA,
        "teacher_model_checkpoint":pin["repo"],"teacher_model_revision":pin["rev"],
        "teacher_tokenizer_sha256":pin["sha"],
        "teacher_chat_template_sha256":pin["template_sha"],
        "teacher_config_eos_id":pin["model_eos_id"],"teacher_chat_eot_id":pin["eos_id"],
        "teacher_enable_thinking":pin["template_kwargs"].get("enable_thinking","not_supported"),
        "teacher_tokenizer_scoring_mode":"native_unspeculated_exact_template",
        "torch_training_shard_present":False,"production_training_authorized":False,
        "real_native_teacher_logits_measured":False,"teacher_weights_loaded":False,
        "student_terminal_not_valid_kd":True,
        "teacher_scoring_request_format":"T64RQ002",
        "teacher_scoring_request_sha256":sha_bytes(raw),
        "row_index_sha256":sha_bytes(content),"counts":counts,
        "loss_recommendation":"first-byte only on exact UTF-8 common answer prefix; CE-only newline/EOS",
        "limitations":["Student per-role content tokens include a synthetic LF, which is not native teacher message EOT.",
                       "Source answer-byte prefix matches, not literal equality of disparate native role serializations.",
                       "Teacher EOT is scored only diagnostically; unaligned student EOS remains ordinary CE.",
                       "No teacher weights or real probabilities have been evaluated.",
                       "C1 is source-scoped accepted for scoring, not global disjointness certification or training approval."],
        "retention":"Private source-derived requests retained until Nov 30 campaign and experiment reconciliation."
    }
    out.mkdir(parents=True,mode=0o700,exist_ok=False)
    for name,b in [("requests.bin",raw),("row_index.jsonl",content),
                   ("MANIFEST.json",(json.dumps(result,sort_keys=True,indent=2)+"\n").encode())]:
        with (out/name).open("xb") as f:f.write(b)
    if readback_requests((out/"requests.bin").read_bytes())!=reqs or sha_file(
       out/"row_index.jsonl")!=result["row_index_sha256"]:
        raise IOError("C1 teacher score inputs failed physical readback")
    if json.loads((out/"MANIFEST.json").read_text())!=result:
        raise IOError("receipt failed independent readback")
    print(json.dumps({"model":kind,"output":str(out),"manifest_sha256":sha_file(
        out/"MANIFEST.json"),"teacher_scoring_request_sha256":result[
        "teacher_scoring_request_sha256"],"counts":counts},indent=2))

def main():
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--c1",type=Path,required=True)
    a.add_argument("--models",type=Path,required=True)
    a.add_argument("--kind",choices=sorted(pinned.PINS),required=True)
    a.add_argument("--out",type=Path,required=True)
    args=a.parse_args()
    build(args.c1,args.models,args.kind,args.out)

if __name__=="__main__":
    main()
