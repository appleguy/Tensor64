#!/usr/bin/env python3
"""SCO-396 bounded native Windows GPU1 original TRAIN-prefix fullhead scorer.

Source roles: original selected smol-smoltalk TRAIN, distinct family INNER_DEV.
For four independent original TRAIN user turns, renders the official Mellum
user/assistant chat template, byte-roundtrips the EXACT same prompt through
original selected student BPE, independently records teacher BOS/EOT markers,
and scores all 98,304 REAL native next-token source probabilities at assistant
answer byte prefix length zero. No diagnostic prompt is admitted as TRAIN.

The student does not yet have dedicated native role control IDs. Literal
role-byte identity is verified, semantic native-control equivalence is NOT.
Actual source 258 first-byte/EOT events are private/off-console, and do not
claim exact multi-native-token student likelihood or Q8/BF16 fidelity.
"""
from __future__ import annotations
from collections import Counter
import argparse
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import secrets
import socket
import struct
import subprocess
import time
from urllib.error import HTTPError, URLError

import gpu1_mellum_fullhead_v2 as teacher
import gpu_projection as admission
from gpu2_mellum_ce_canary import verify_idle_ollama
from mellum_native_nextbyte_eot_v1 import extract_native_first_bytes
from tokenizers import Tokenizer

UUID=admission.GPU_UUIDS[1]
PORT=19586
WIDTH=98304
SOURCE_ROLE_START=27
SOURCE_ROLE_END=28
SOURCE_EOT=28
SOURCE_ENDOFTEXT=0
SRC_TOKENIZER_SHA="58548a346eb073e5132bf7d8ad17dc6971bca36ade378ca4d2bfbc49bf60da2a"
STUDENT_SHA="cd8250ba09636b61cfd6a235a1eba55093bf717bc7c400a9dfe4c4c68d875582"
MAX_SECONDS=150

def sha(path):
    d=hashlib.sha256()
    with Path(path).open("rb") as f:
        for buf in iter(lambda:f.read(4<<20),b""):d.update(buf)
    return d.hexdigest()

def save_json_once(path,doc):
    with Path(path).open("x",encoding="utf-8") as f:
        json.dump(doc,f,sort_keys=True,indent=2,ensure_ascii=False,allow_nan=False)
        f.write("\n")

def validate_selected(args):
    source_sha=sha(args.selection)
    if source_sha!=args.selection_sha:
        raise ValueError("Source-pinned private TRAIN/inner-DEV selection drift")
    src=json.loads(args.selection.read_text(encoding="utf-8"))
    if src.get("schema")!="sco396-native-mellum-source-role-selection-v1":
        raise ValueError("Wrong original source selection schema")
    tr,dev=src["training_examples"],src["inner_dev_examples"]
    if len(tr)!=4 or len(dev)!=4:
        raise ValueError("Need four selected original TRAIN, four distinct INNER_DEV")
    if {r["source"] for r in tr}&{r["source"] for r in dev}:
        raise ValueError("TRAIN and original-source INNER_DEV family overlap")
    if len({r["digest"] for r in tr+dev})!=8:
        raise ValueError("TRAIN and inner-DEV digest collision")
    for expected,rows in (("TRAIN",tr),("INNER_DEV",dev)):
        for r in rows:
            if (r["role"]!=expected or
                hashlib.sha256((r["user"]+"\0"+r["answer"]).encode("utf-8")).hexdigest()!=r["digest"] or
                not r["answer"].isascii()):
                raise ValueError("Private source digest/role/English output mismatch")
    if sha(args.source_tokenizer)!=SRC_TOKENIZER_SHA or sha(args.student)!=STUDENT_SHA:
        raise RuntimeError("Original native teacher or student tokenizer SHA drift")
    original=json.loads(args.source_tokenizer.read_text(encoding="utf-8"))
    special={row["content"]:int(row["id"]) for row in original.get("added_tokens",[])
             if row.get("special")}
    if (special.get("<|im_start|>")!=SOURCE_ROLE_START or
        special.get("<|im_end|>")!=SOURCE_ROLE_END or
        special.get("<|endoftext|>")!=SOURCE_ENDOFTEXT):
        raise RuntimeError("Original native Mellum role IDs did not match pinned source")
    first,controls,invalid=extract_native_first_bytes(original)
    if len(first)!=WIDTH or invalid!=0 or first[SOURCE_EOT]!=256:
        raise RuntimeError("Original teacher source BPE byte/EOT map invalid")
    student=Tokenizer.from_file(str(args.student))
    if student.get_vocab_size(with_added_tokens=True)!=16384:
        raise RuntimeError("Selected original student ID width changed")
    return src,tr,dev,first,student,controls

def check_visible_prompt(prompt,row,tokens,student):
    if (not isinstance(prompt,str) or
        not prompt.startswith("<|im_start|>user\n") or
        not prompt.endswith("<|im_start|>assistant\n") or
        "<|im_end|>\n<|im_start|>assistant\n" not in prompt):
        raise RuntimeError("Original teacher user/assistant official role template malformed")
    if row["user"] not in prompt:
        raise RuntimeError("Original selected user message missing from teacher official template")
    if row["answer"] in prompt:
        raise RuntimeError("Reference assistant answer leaked into teacher scoring prefix")
    if any(x in row["user"] for x in ("<|im_start|>","<|im_end|>")):
        raise RuntimeError("Untrusted source text contains a role control delimiter")
    if (not isinstance(tokens,list) or
        len(tokens)<6 or tokens.count(SOURCE_ROLE_START)<2 or
        tokens.count(SOURCE_ROLE_END)<1):
        raise RuntimeError("Original teacher native BOS/EOT role token parsing unqualified")
    enc=student.encode(prompt,add_special_tokens=False).ids
    if (len(enc)<6 or any(not 2<=x<16384 for x in enc) or
        student.decode(enc,skip_special_tokens=False)!=prompt):
        raise RuntimeError("Student native16K cannot exact-byte decode teacher role prompt")
    answer_ids=student.encode(row["answer"],add_special_tokens=False).ids
    if (not answer_ids or any(not 2<=x<16384 for x in answer_ids) or
        student.decode(answer_ids,skip_special_tokens=False)!=row["answer"] or
        student.decode(enc+answer_ids,skip_special_tokens=False)!=prompt+row["answer"]):
        raise RuntimeError("Actual assistant answer UTF-8 boundary is not student-byte faithful")
    return {
        "teacher_prompt_raw_byte_sha256":hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
        "student_decoded_prompt_raw_byte_sha256":hashlib.sha256(student.decode(enc,skip_special_tokens=False).encode("utf-8")).hexdigest(),
        "exact_teacher_student_visible_prefix_bytes":True,
        "teacher_native_role_start27_count":tokens.count(SOURCE_ROLE_START),
        "teacher_native_role_end28_count":tokens.count(SOURCE_ROLE_END),
        "teacher_native_endoftext0_count":tokens.count(SOURCE_ENDOFTEXT),
        "teacher_native_EOT28_count":tokens.count(SOURCE_EOT),
        "teacher_model_role_control_tokens_parse_as_special":True,
        "student_role_delimiters_encoded_as_ordinary_bytes":True,
        "student_dedicated_role_control_semantics_qualified":False,
        "teacher_prompt_original_tokens":len(tokens),
        "student_prompt_original_tokens":len(enc),
        "student_answer_original_tokens":len(answer_ids),
        "visible_assistant_answer_prefix_scored_raw_bytes":0,
        "full_visible_answer_roundtrip_sha256":hashlib.sha256(
            (prompt+row["answer"]).encode("utf-8")).hexdigest(),
        "student_first_answer_byte":row["answer"].encode("utf-8")[0],
        "prompt_is_official_teacher_chat_template":True,
    }

def project_native_nextbyte(native_logps,first):
    bins=[0.0]*258
    for i in range(WIDTH):
        lp=native_logps[i]
        if not math.isfinite(lp):
            raise RuntimeError("Nonfinite native source logprob at full-head projection")
        p=math.exp(lp) if lp>-745 else 0.
        bins[first[i]]+=p
    mass=math.fsum(bins)
    if abs(mass-1)>2e-4 or not all(math.isfinite(v) and v>=0 for v in bins):
        raise RuntimeError(f"Observed source full mass invalid: {mass}")
    # Only AFTER independent complete-head coverage, adjust serialized
    # logprob rounding. Never top-K-normalize a truncated distribution.
    normalized=[v/mass for v in bins]
    if abs(math.fsum(normalized)-1)>2e-7:
        raise RuntimeError("Complete source 258-event conditional normalization failed")
    return bins,normalized,mass

def run(args):
    if os.name!="nt":raise RuntimeError("Native WRX80 Windows only")
    if args.out.exists():raise FileExistsError("Create-only output directory occupied")
    _,train,dev,first,student,controls=validate_selected(args)
    if args.model.stat().st_size!=teacher.EXPECTED_MODEL_BYTES:
        raise RuntimeError("Original pinned source GGUF size changed")
    exe=args.runtime/"bin"/"llama-server.exe"
    if not exe.is_file():raise RuntimeError("Official pinned llama server missing")
    teacher.PORT=PORT
    if not teacher.port_free():raise RuntimeError("Loopback teacher port is occupied")
    admission.GPU_INDEX=1
    admission.GPU_UUID=UUID
    ollama=verify_idle_ollama()
    pre=admission.gpu_preflight()
    pre["idle_ollama"]=ollama
    holder=f"t64-sco396-gpu1-realtrain-fourhead-{os.getpid()}"
    admission.atomic_lease("free",holder,"original TRAIN source-aligned full Mellum head",
                           "SCO-396 independent single GPU1 native 98304 x4")
    child=None
    token=secrets.token_urlsafe(32)
    start=time.monotonic()
    peak=pre["gpu"]["memory_used_mib"]
    aggregate=None
    failure=None
    try:
        args.out.mkdir(mode=0o700,parents=True)
        if not any(x.startswith(f"1\t{holder}\t") for x in
                   admission.LEASE.read_text(encoding="utf-8-sig").splitlines()):
            raise RuntimeError("Canonical GPU1 exclusive CAS holder mismatch")
        state=admission.gpu_state()
        busy,_=admission.other_compute_users()
        if busy or state["uuid"]!=UUID or state["memory_used_mib"]>256:
            raise RuntimeError("GPU1 changed live identity or foreign process owner")
        env=os.environ.copy()
        env["PATH"]=str(args.runtime/"cudart")+";"+str(args.runtime/"bin")+";"+env["PATH"]
        env["CUDA_VISIBLE_DEVICES"]=UUID
        env["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"
        env["GGML_CUDA_ENABLE_UNIFIED_MEMORY"]="0"
        cmd=[str(exe),"--model",str(args.model),
          "--offline","--host","127.0.0.1","--port",str(PORT),
          "--api-key",token,"--no-webui","--device","CUDA0",
          "--main-gpu","0","--split-mode","none","--fit","off",
          "--n-gpu-layers","99","--n-cpu-moe","0",
          "--override-tensor",r"token_embd\.weight=CUDA0",
          "--ctx-size","512","--parallel","1",
          "--batch-size","128","--ubatch-size","128",
          "--no-warmup","--log-verbosity","4",
          "--log-file",str(args.out/"BACKEND_PRIVATE.log")]
        with (args.out/"STDOUT_PRIVATE.log").open("xb") as stdout, \
             (args.out/"STDERR_PRIVATE.log").open("xb") as stderr:
            child=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,
                                   stdout=stdout,stderr=stderr,env=env)
            ready=False
            while time.monotonic()-start<85:
                if child.poll() is not None:
                    raise RuntimeError(f"Teacher quit before GPU1 ready: {child.returncode}")
                try:
                    h,_=teacher.api("/health",token,timeout=1)
                    if h.get("status")=="ok":
                        ready=True
                        break
                except (URLError,HTTPError,TimeoutError,ConnectionError):
                    pass
                time.sleep(.5)
            if not ready:raise TimeoutError("Teacher did not load within 85s")
            state=admission.gpu_state()
            peak=max(peak,state["memory_used_mib"])
            if state["uuid"]!=UUID or state["memory_free_mib"]<2048:
                raise RuntimeError("GPU1 active VRAM/UUID headroom changed")
            teacher.verify_live_owners(child.pid,ollama)
            scored=[]
            private=[]
            dev_private=[]
            def render(row):
                response,_=teacher.api("/apply-template",token,{
                    "messages":[{"role":"user","content":row["user"]}]
                },timeout=15)
                prompt=response.get("prompt")
                if not isinstance(prompt,str) or not prompt:
                    raise RuntimeError("Official teacher template missing")
                ids_resp,_=teacher.api("/tokenize",token,{
                    "content":prompt,"parse_special":True,"add_special":False
                },timeout=15)
                ids=ids_resp.get("tokens")
                proof=check_visible_prompt(prompt,row,ids,student)
                return prompt,proof
            for i,row in enumerate(train):
                if time.monotonic()-start>MAX_SECONDS:
                    raise TimeoutError("Bounded teacher multi-head time exceeded")
                teacher.verify_live_owners(child.pid,ollama)
                prompt,proof=render(row)
                req={"prompt":prompt,"n_predict":1,
                     "n_probs":WIDTH,"temperature":-1.0,
                     "samplers":["temperature"],"top_k":0,"top_p":1.0,
                     "min_p":0.0,"post_sampling_probs":False,
                     "cache_prompt":False,"stream":False,
                     "return_tokens":True,"seed":20261103+i}
                t=time.monotonic()
                response,raw=teacher.api("/completion",token,req,timeout=45)
                info,top=teacher.extract_probs(response)
                audit,logp=teacher.numerical_audit(top)
                if not audit["full_mass_proven"]:
                    raise RuntimeError("Full source native 98,304 posterior incomplete")
                rawpath=args.out/f"{row['sample_id']}_COMPLETE_NATIVE_HEAD_PRIVATE.json"
                with rawpath.open("xb") as f:f.write(raw)
                bins,normalized,total=project_native_nextbyte(logp,first)
                expected=proof["student_first_answer_byte"]
                if not 0<=expected<256 or normalized[expected]<=0:
                    raise RuntimeError("Actual TRAIN next assistant byte absent from real teacher row")
                roles={
                  "sample_id":row["sample_id"],
                  "original_source_role":"TRAIN",
                  "original_source_family":row["source"],
                  "original_source_document_SHA256":row["digest"],
                  "raw_user_SHA256":row["user_sha256"],
                  "raw_assistant_SHA256":row["answer_sha256"],
                  "assistant_answer_utf8_bytes":row["answer_utf8_bytes"],
                  "byte_alignment":proof,
                  "source_original_head_classes":audit["token_class_records"],
                  "source_raw_native_head_JSON_SHA256":sha(rawpath),
                  "source_full_head_mass_before_rounding_adjust":total,
                  "source_logprob_mass_coverage_confirmed":audit["full_mass_proven"],
                  "native_EOT28_mass_raw":bins[256],
                  "unmatched_control_mass_raw":bins[257],
                  "actual_training_nextbyte_probability_normalized":normalized[expected],
                  "real_teacher_original_nextbyte_EOT258_sha256":hashlib.sha256(
                      struct.pack("<258f",*normalized)).hexdigest(),
                  "one_teacher_next_token_event_not_full_student_token_likelihood":True,
                  "teacher_native_role_uses_source_special_IDs":True,
                  "student_native_role_token_IDs_not_equivalent":True,
                  "row_elapsed_s":round(time.monotonic()-t,3),
                }
                # Full original TRAIN text, prompt and one real teacher distribution
                # remain private, never committed or sent to Paperclip.
                private.append({
                    **row,"teacher_official_prompt":prompt,
                    "teacher_258_original_mass":total,
                    "teacher_258_raw":bins,"teacher_258_normalized":normalized,
                    "alignment":proof,
                    "source_original_native_head_SHA256":sha(rawpath),
                })
                scored.append(roles)
                print("REAL_TEACHER_TRAIN_ROW_SCORING_OK",json.dumps({
                    "row":row["sample_id"],"family":row["source"],
                    "native_head":audit["token_class_records"],
                    "raw_visible_match":proof["exact_teacher_student_visible_prefix_bytes"],
                    "teacher_native_role_start27":proof["teacher_native_role_start27_count"],
                    "teacher_native_role_end28":proof["teacher_native_role_end28_count"],
                    "real_source_mass":round(total,9),
                    "nextbyte_positive":normalized[expected]>0},sort_keys=True),flush=True)
            # Render dev role controls also, WITHOUT teacher label generation.
            for row in dev:
                prompt,proof=render(row)
                dev_private.append({**row,"teacher_official_prompt":prompt,"alignment":proof})
            save_json_once(args.out/"TRAIN_ALIGNED_REAL_TEACHER_EVENTS_PRIVATE.json",{
                "schema":"sco396-real-mellum-source-aligned-258-sft-train-only-v1",
                "train":private,"inner_dev":dev_private,
                "original_selection_file_sha256":sha(args.selection),
                "source_teacher_tokenizer_sha256":SRC_TOKENIZER_SHA,
                "original_selected_student_tokenizer_sha256":STUDENT_SHA,
                "source_teacher_native_control_ids":sorted(controls),
                "source_original_im_start_ID":SOURCE_ROLE_START,
                "source_original_im_end_EOT_ID":SOURCE_ROLE_END,
                "source_original_endoftext_ID":SOURCE_ENDOFTEXT,
                "source_role":"TRAIN ONLY, no locked eval, one next-native token at assistant output prefix length 0",
                "actual_train_KD_event_rows":len(private),
                "student_role_delimiter_semantics_identical_to_teacher_special_IDS":False,
                "visible_UTF8_assistant_prefix_byte_alignment_verified":True,
                "full_native_teacher_98304_classes_verified":True,
                "all_original_private_text_retained_off_git":True,
            })
            state=admission.gpu_state()
            peak=max(peak,state["memory_used_mib"])
            teacher.verify_live_owners(child.pid,ollama)
            aggregate={
                "schema":"sco396-real-mellum-original-TRAIN-4x98k-complete-head-v1",
                "source":"original TRAIN only; 2 smol-magpie-ultra-short plus 2 smol-contraints",
                "source_selection_sha256":sha(args.selection),
                "source_selected_train_count":len(train),
                "source_distinct_inner_dev_count":len(dev),
                "source_family_partition_disjoint":True,
                "semantic_disjointness_not_independently_certified":True,
                "model":"Mellum2 Instruct Q8_0 native source 98,304",
                "model_original_model_SHA256_from_previous_validation":teacher.EXPECTED_MODEL_SHA,
                "model_fresh_13GB_rehash_performed":False,
                "source_teacher_tokenizer_original_SHA256":SRC_TOKENIZER_SHA,
                "selected_student_tokenizer_original_SHA256":STUDENT_SHA,
                "teacher_native_EOS_EOT_ID":28,
                "teacher_native_role_start_ID":SOURCE_ROLE_START,
                "teacher_native_endoftext_ID":SOURCE_ENDOFTEXT,
                "original_teacher_role_special_ids_in_source_prompt_verified":True,
                "student_role_controls_encoded_as_ordinary_visible_bytes":True,
                "native_student_dedicated_role_semantics_verified":False,
                "exact_rendered_prefix_visible_UTF8_bytes_match_student_encoder":True,
                "source_teacher_EOT_and_unmatched_controls_separated":True,
                "source_256_bytes_plus_EOT_plus_residual":258,
                "all_source_heads_full_98304_without_topK":True,
                "no_topK_renormalization":True,
                "full_mass_precision_normalization_only_after_head_coverage":True,
                "teacher_multi_native_token_student_continuation_not_qualified":True,
                "independent_Q8_BF16_model_fidelity_not_qualified":True,
                "source_role_is_TRAIN_not_diagnostic_or_locked_eval":True,
                "scored":scored,
                "private_train_teacher_events_SHA256":sha(args.out/"TRAIN_ALIGNED_REAL_TEACHER_EVENTS_PRIVATE.json"),
                "GPU1_peak_mib":peak,
                "GPU1_start_mib":pre["gpu"]["memory_used_mib"],
                "GPU0_original_DeepSeek_untouched":True,
                "GPU2_student_training_unchanged":True,
                "one_shot_bearer_loopback_service_private_and_ephemeral":True,
                "UTC":dt.datetime.now(dt.timezone.utc).isoformat(),
                "wall_seconds":round(time.monotonic()-start,2),
            }
    except BaseException as exc:
        failure={"type":type(exc).__name__,"message":str(exc)[:1500],
                 "elapsed":round(time.monotonic()-start,2)}
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            try:child.wait(timeout=12)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=5)
        admission.atomic_lease(holder,"free","SCO-396 original TRAIN teacher scoring finished","")
    free=any(r.startswith("1\tfree\t") for r in
             admission.LEASE.read_text(encoding="utf-8-sig").splitlines())
    closed=teacher.port_free()
    if not free or not closed:
        raise RuntimeError("GPU1 exact CAS lease or source-scoped loopback cleanup failed")
    if failure is not None:
        save_json_once(args.out/"FAILURE_REAL_TRAIN_SCORING.json",{
            "schema":"sco396-train-scoring-failure-v1",
            "failure":failure,"gpu1_lease_returned_to_free":free,
            "localhost_service_closed":closed,
            "source_receipts_retained":True,
            "no_KD_train_labels_admitted":True,
        })
        raise RuntimeError("Original TRAIN GPU1 scoring failed: "+str(failure))
    aggregate.update({
        "gpu1_lease_returned_to_free":free,
        "localhost_service_closed":closed,
        "backend_info_log_SHA256":sha(args.out/"BACKEND_PRIVATE.log"),
    })
    log=(args.out/"BACKEND_PRIVATE.log").read_text(encoding="utf-8",errors="replace")
    import re
    off=re.search(r"offloaded\s+(\d+)\s*/\s*(\d+)\s+layers to GPU",log)
    gpu=re.search(r"CUDA0 model buffer size\s*=\s*([\d.]+)\s+MiB",log)
    cpu=re.findall(r"(?:CPU_Mapped|CPU) model buffer size\s*=\s*([\d.]+)\s+MiB",log)
    aggregate["gpu_all_layers_offloaded"]=(bool(off) and
        int(off.group(1))==int(off.group(2))==29)
    aggregate["gpu_model_buffer_mib"]=float(gpu.group(1)) if gpu else None
    aggregate["cpu_model_weight_buffer_mib"]=sum(float(x) for x in cpu)
    if (not aggregate["gpu_all_layers_offloaded"] or
        not aggregate["gpu_model_buffer_mib"] or
        aggregate["gpu_model_buffer_mib"]<12000 or
        aggregate["cpu_model_weight_buffer_mib"]>0.1):
        raise RuntimeError("GPU1 model weight residency failed after original TRAIN scoring")
    save_json_once(args.out/"TRAIN_TEACHER_SCORING_AGGREGATE.json",aggregate)
    print("SCO396_REAL_TRAIN_TEACHER_4_FULLHEAD_OK",json.dumps({
        "train_rows":len(aggregate["scored"]),"dev_rows":len(dev),
        "gpu_peak_mib":peak,
        "on_gpu29":aggregate["gpu_all_layers_offloaded"],
        "private_SHA256":aggregate["private_train_teacher_events_SHA256"],
        "aggregate_SHA256":sha(args.out/"TRAIN_TEACHER_SCORING_AGGREGATE.json"),
        "gpu1_lease_free":free},sort_keys=True),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--selection",type=Path,required=True)
    p.add_argument("--selection-sha",required=True)
    p.add_argument("--source-tokenizer",type=Path,required=True)
    p.add_argument("--student",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--runtime",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())

if __name__=="__main__":main()
