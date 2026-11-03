#!/usr/bin/env python3
"""GPU1 real Mellum multi-native-token byte-prefix bound (training-side only).

A true private TRAIN first-assistant-answer prefix is scored with original
source token ID continuations through a one-shot llama.cpp model server.
Original source path is an ARRAY OF NATIVE IDs, never retokenized text.
Each queried full 98,304-way head is retained privately. Bounded dynamic
program computes P(next 3 decoded answer bytes begin with target) lower/upper,
with unresolved branches explicit. No teacher machinery on N64.
"""
from __future__ import annotations
import argparse
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import socket
import time
import subprocess
from urllib.error import URLError,HTTPError

import gpu_projection as admission
import gpu1_mellum_fullhead_v2 as teacher
from gpu2_mellum_ce_canary import verify_idle_ollama
from sco396_bounded_native_continuation_v1 import (
    compose_byte_prefix,ContinuationLimits,score_complete_head)
from sco396_ascii_native_student_v1 import ASCII_BYTES,require_ascii

PORT=19587
WIDTH=98304
MODEL_SHA="273d13d353607111534c5c2beace7d89b8f0ebe259db56ee0878e5c5bb79e7a2"
ORIG_TEACHER_TOK_SHA="58548a346eb073e5132bf7d8ad17dc6971bca36ade378ca4d2bfbc49bf60da2a"
ORIG_SOURCE_SHA="f59585f4c9ccefb7a903cc92952ff861d0668a75f5c2e78351358d8947b501ba"
MAX_WALL_S=165
MAX_HEAD_CALLS=8
TARGET_FIRST_BYTES=3

def sha(path):
    d=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(4<<20),b""):d.update(b)
    return d.hexdigest()

def save_once(path,data):
    with path.open("x",encoding="utf-8") as f:
        json.dump(data,f,sort_keys=True,indent=2,allow_nan=False)
        f.write("\n")

def teacher_original_pieces(data):
    expected=data.get("model",{}).get("vocab")
    if data.get("model",{}).get("type")!="BPE" or len(expected)!=WIDTH:
        raise ValueError("Teacher original native BPE output width not 98,304")
    specials={int(t["id"]):t["content"] for t in data.get("added_tokens",[])
              if t.get("special")}
    if (specials.get(27)!="<|im_start|>" or
        specials.get(28)!="<|im_end|>" or
        specials.get(0)!="<|endoftext|>"):
        raise ValueError("Original Mellum source special EOS/BOS IDs mismatch")
    from mellum_native_nextbyte_eot_v1 import byte_inverse
    inverse=byte_inverse()
    pieces=[None]*WIDTH
    seen=bytearray(WIDTH)
    for glyph,i in expected.items():
        if not isinstance(i,int) or not 0<=i<WIDTH or seen[i]:
            raise ValueError("Duplicate source native ID")
        seen[i]=1
        if i in specials:continue
        try:
            piece=bytes(inverse[c] for c in glyph)
        except KeyError as e:raise ValueError("Unknown original ByteLevel glyph") from e
        if not piece:raise ValueError("Empty original source native piece")
        pieces[i]=piece
    if not all(seen):
        raise ValueError("Original native teacher source ID gap")
    return pieces,frozenset(specials),frozenset((0,28))

def source_input(args):
    if sha(args.source)!=ORIG_SOURCE_SHA or sha(args.teacher_tokenizer)!=ORIG_TEACHER_TOK_SHA:
        raise RuntimeError("Original real TRAIN row or teacher native tokenizer SHA drift")
    doc=json.loads(args.source.read_text(encoding="utf-8"))
    if doc.get("schema")!="sco396-real-mellum-source-aligned-258-sft-train-only-v1":
        raise ValueError("Source original private TRAIN role evidence invalid")
    row=doc.get("train",[None])[0]
    if not isinstance(row,dict) or row.get("sample_id")!="T0" or row.get("role")!="TRAIN":
        raise RuntimeError("Not first original TRAIN sample")
    if row.get("source")!="smol-magpie-ultra-short":
        raise RuntimeError("Original expected source-family membership mismatch")
    if hashlib.sha256((row["user"]+"\0"+row["answer"]).encode("utf-8")).hexdigest()!=row["digest"]:
        raise RuntimeError("Original user/answer digest failed")
    prompt=row["teacher_official_prompt"]
    if not prompt.startswith("<|im_start|>user\n") or not prompt.endswith("<|im_start|>assistant\n"):
        raise RuntimeError("Original teacher chat role prefix not native")
    if row["answer"] in prompt:
        raise RuntimeError("Reference assistant answer leaked into model input")
    raw=require_ascii(row["answer"])
    target=raw[:TARGET_FIRST_BYTES]
    if len(target)!=3:
        raise RuntimeError("Target prefix not 3 raw ASCII bytes")
    if any(x not in ASCII_BYTES for x in target):
        raise RuntimeError("Non-ASCII target in owner English-only study")
    pieces,specials,terminators=teacher_original_pieces(
        json.loads(args.teacher_tokenizer.read_text(encoding="utf-8")))
    return row,prompt,target,pieces,specials,terminators

def run(args):
    if os.name!="nt":
        raise RuntimeError("Native Windows CUDA only; no WSL")
    if args.out.exists():
        raise FileExistsError("Write-once original native continuation output exists")
    row,prompt,target,pieces,specials,terminators=source_input(args)
    if args.model.stat().st_size!=teacher.EXPECTED_MODEL_BYTES:
        raise RuntimeError("Original pinned Mellum teacher model length changed")
    executable=args.runtime/"bin"/"llama-server.exe"
    if not executable.is_file():
        raise RuntimeError("Official existing Windows local model runtime missing")
    teacher.PORT=PORT
    if not teacher.port_free():
        raise RuntimeError("Loopback port not available; do not touch other service")
    admission.GPU_INDEX=1
    admission.GPU_UUID=teacher.GPU_UUID
    ollama=verify_idle_ollama()
    pre=admission.gpu_preflight()
    holder=f"t64-sco396-gpu1-native-multitoken-{os.getpid()}"
    admission.atomic_lease("free",holder,"bounded real native source-token continuation",
                           "SCO-396 single GPU1 actual 3-byte TRAIN prefix")
    child=None
    key=secrets.token_urlsafe(32)
    started=time.monotonic()
    failure=None
    result=None
    peak=pre["gpu"]["memory_used_mib"]
    try:
        args.out.mkdir(parents=True,mode=0o700)
        if not any(x.startswith(f"1\t{holder}\t") for x in
                   admission.LEASE.read_text(encoding="utf-8-sig").splitlines()):
            raise RuntimeError("GPU1 canonical CAS holder missing")
        env=os.environ.copy()
        env["PATH"]=str(args.runtime/"cudart")+";"+str(args.runtime/"bin")+";"+env["PATH"]
        env["CUDA_VISIBLE_DEVICES"]=teacher.GPU_UUID
        env["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"
        env["GGML_CUDA_ENABLE_UNIFIED_MEMORY"]="0"
        cmd=[
          str(executable),"--model",str(args.model),
          "--offline","--host","127.0.0.1","--port",str(PORT),
          "--api-key",key,"--no-webui",
          "--device","CUDA0","--main-gpu","0","--split-mode","none",
          "--fit","off","--n-gpu-layers","99","--n-cpu-moe","0",
          "--override-tensor",r"token_embd\.weight=CUDA0",
          "--ctx-size","512","--parallel","1",
          "--batch-size","128","--ubatch-size","128",
          "--no-warmup","--log-verbosity","4",
          "--log-file",str(args.out/"BACKEND_PRIVATE.log"),
        ]
        with (args.out/"STDOUT_PRIVATE.log").open("xb") as stdout, \
             (args.out/"STDERR_PRIVATE.log").open("xb") as stderr:
            child=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,
                                   stdout=stdout,stderr=stderr,env=env)
            ready=False
            while time.monotonic()-started<85:
                if child.poll() is not None:
                    raise RuntimeError("Source model quit before ready")
                try:
                    r,_=teacher.api("/health",key,timeout=1)
                    if r.get("status")=="ok":
                        ready=True
                        break
                except (URLError,HTTPError,TimeoutError,ConnectionError):
                    pass
                time.sleep(.5)
            if not ready:raise TimeoutError("Original source model did not initialize")
            g=admission.gpu_state()
            peak=max(peak,g["memory_used_mib"])
            if g["uuid"]!=teacher.GPU_UUID or g["memory_free_mib"]<2048:
                raise RuntimeError("Target GPU1 UUID or positive memory reserve changed")
            teacher.verify_live_owners(child.pid,ollama)
            tok,_=teacher.api("/tokenize",key,{
                "content":prompt,"parse_special":True,"add_special":False},timeout=15)
            prompt_ids=tok.get("tokens")
            if (not isinstance(prompt_ids,list) or
                prompt_ids.count(27)<2 or prompt_ids.count(28)<1 or
                any(not isinstance(v,int) or not 0<=v<WIDTH for v in prompt_ids)):
                raise RuntimeError("Original teacher native role/EOT prompt token IDs invalid")
            if len(prompt_ids)+MAX_HEAD_CALLS>=512:
                raise RuntimeError("Model context for exact continuation exceeds budget")
            prompt_id_sha=hashlib.sha256(struct_pack_ids(prompt_ids)).hexdigest()
            queried=[]
            heads={}
            query_times=[]
            def head_for_path(history):
                nonlocal peak
                if history in heads:
                    return heads[history]
                if time.monotonic()-started>MAX_WALL_S:
                    raise TimeoutError("Bounded teacher native continuation elapsed")
                if len(queried)>=MAX_HEAD_CALLS:
                    raise RuntimeError("Continuation algorithm requested >max full-head compute budget")
                teacher.verify_live_owners(child.pid,ollama)
                ids=prompt_ids+list(history)
                req={
                  "prompt":ids,
                  "n_predict":1,"n_probs":WIDTH,
                  "temperature":-1.0,"samplers":["temperature"],
                  "top_k":0,"top_p":1.0,"min_p":0.0,
                  "post_sampling_probs":False,"cache_prompt":False,
                  "stream":False,"return_tokens":True,
                  "seed":20261103,
                }
                t=time.monotonic()
                response,raw=teacher.api("/completion",key,req,timeout=35)
                elapsed=round(time.monotonic()-t,3)
                recorded_prompt=response.get("prompt")
                # llama.cpp may return processed native ID list or no prompt;
                # array is strongest source-token identity evidence.
                if isinstance(recorded_prompt,list) and recorded_prompt!=ids:
                    raise RuntimeError("Native source-token prompt rewritten or re-tokenized")
                sample,top=teacher.extract_probs(response)
                if len(top)!=WIDTH:
                    raise RuntimeError("Source continuation native head truncated")
                # Independent all-original-ID structural proof, no top-K.
                logprob=[None]*WIDTH
                seen=bytearray(WIDTH)
                for item in top:
                    i=item.get("id")
                    v=item.get("logprob")
                    if (type(i) is not int or not 0<=i<WIDTH or seen[i] or
                        not isinstance(v,(int,float)) or math.isnan(v) or v>1e-5):
                        raise RuntimeError("Original token head contains duplicate or invalid ID")
                    seen[i]=1
                    logprob[i]=float(v)
                if not all(seen):
                    raise RuntimeError("Full native source output ID gap")
                q,headproof=score_complete_head(
                    [(i,logprob[i]) for i in range(WIDTH)],WIDTH)
                path_id="root" if not history else "_".join(str(x) for x in history)
                rawpath=args.out/f"FULL_NATIVE_SOURCE_HEAD_{path_id}_PRIVATE.json"
                with rawpath.open("xb") as file:file.write(raw)
                info={
                  "native_source_history_ids":list(history),
                  "native_prefix_input_ids_sha256":hashlib.sha256(struct_pack_ids(ids)).hexdigest(),
                  "native_prefix_num_model_input_tokens":len(ids),
                  "api_returned_prompt_type":type(recorded_prompt).__name__,
                  "API_processed_prompt_native_list_matches":isinstance(recorded_prompt,list) and recorded_prompt==ids,
                  "native_head_original_full_width":WIDTH,
                  "raw_fullhead_SHA256":sha(rawpath),
                  "original_mass_before_rounding_adjust":headproof["serialized_unrenormalized_mass"],
                  "elapsed_s":elapsed,
                }
                queried.append(info)
                heads[history]=q
                query_times.append(elapsed)
                g=admission.gpu_state()
                peak=max(peak,g["memory_used_mib"])
                if g["uuid"]!=teacher.GPU_UUID:
                    raise RuntimeError("GPU1 changed device UUID mid-composition")
                print("REAL_TEACHER_NATIVE_CONTINUATION_HEAD",json.dumps({
                    "path_tokens":len(history),
                    "fullhead":WIDTH,
                    "mass":round(headproof["serialized_unrenormalized_mass"],9),
                    "duration_s":elapsed},sort_keys=True),flush=True)
                return q
            limits=ContinuationLimits(max_head_calls=MAX_HEAD_CALLS,
                                      max_token_depth=4,max_target_bytes=8,
                                      max_source_width=WIDTH)
            result=compose_byte_prefix(target,pieces,head_for_path,limits,
                        eot_ids=terminators,max_unknown_control_mass=.05)
            # All queries are source native ID sequences; callback is obliged
            # to verify full class coverage before any source probability.
            if len(queried)!=result["source_model_full_head_evaluations"]:
                raise RuntimeError("Source native continuation query receipts missing")
            save_once(args.out/"FULL_NATIVE_CONTINUATION_QUERIES_PRIVATE.json",{
                "schema":"sco396-private-real-source-token-paths-v1",
                "source_user_prompt":prompt,
                "source_original_train_answer_SHA256":row["answer_sha256"],
                "actual_target_raw_prefix_bytes":list(target),
                "native_teacher_prompt_IDs":prompt_ids,
                "queries":queried,
                "bounds_full":result,
            })
            result.update({
                "schema":"sco396-real-mellum-source-native-3-byte-prefix-bounds-GPU1-v1",
                "source_role":"original source-pinned TRAIN, never diagnostic/C1/test",
                "source_train_row_original_SHA256":row["digest"],
                "source_train_source_family":row["source"],
                "source_prompt_raw_byte_SHA256":hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                "source_assistant_answer_SHA256":row["answer_sha256"],
                "bounded_target_raw_prefix_SHA256":hashlib.sha256(target).hexdigest(),
                "bounded_target_raw_bytes":len(target),
                "source_model":"Mellum2-12B-A2.5B-Instruct-Q8_0",
                "original_teacher_tokenizer_SHA256":ORIG_TEACHER_TOK_SHA,
                "original_native_vocab_width":WIDTH,
                "native_prompt_source_ID_count":len(prompt_ids),
                "native_prompt_source_IDs_SHA256":prompt_id_sha,
                "native_role_control_ID27_and_ID28_qualified":True,
                "native_ID_array_prompt_not_retokenized":all(q["API_processed_prompt_native_list_matches"] for q in queried),
                "source_special_nonEOT_controls_classified_unknown":True,
                "teacher_Q8_BF16_fidelity_unqualified":True,
                "exact_whole_student_token_probability_not_claimed":True,
                "native_continuation_N64_runtime_components":0,
                "N64_teacher_tokenizer_required":False,
                "original_student_6_tokenizers_unchanged":True,
                "whole_source_model_GPU1_only":True,
                "GPU1_peak_used_mib":peak,
                "one_shot_GPU1_model_elapsed_s":round(time.monotonic()-started,3),
                "source_conditional_query_seconds":query_times,
                "private_all_query_source_SHA256":sha(args.out/"FULL_NATIVE_CONTINUATION_QUERIES_PRIVATE.json"),
            })
    except BaseException as exc:
        failure={"type":type(exc).__name__,"message":str(exc)[:900],
                 "UTC":dt.datetime.now(dt.timezone.utc).isoformat()}
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            try:child.wait(timeout=12)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=4)
        admission.atomic_lease(holder,"free","SCO-396 native continuation finished","")
    free=any(x.startswith("1\tfree\t") for x in
              admission.LEASE.read_text(encoding="utf-8-sig").splitlines())
    if not free or not teacher.port_free():
        raise RuntimeError("GPU1 lease or loopback service cleanup failed")
    if failure:
        save_once(args.out/"CONTINUATION_FAILURE.json",{
            "schema":"sco396-native-continuation-source-v1-failure",
            "failure":failure,"GPU1_lease_released":free,
            "original_partial_source_heads_preserved":True,
            "no_accepted_teacher_continuation_claim":True,
        })
        raise RuntimeError("Bounded REAL original source continuation stopped: "+str(failure))
    result["gpu1_lease_released"]=free
    result["source_server_endpoint_closed"]=True
    save_once(args.out/"BOUNDED_NATIVE_CONTINUATION_AGGREGATE.json",result)
    print("SCO396_REAL_GPU1_MULTI_NATIVE_CONTINUATION_BOUNDED",json.dumps({
        "native_fullhead_calls":result["source_model_full_head_evaluations"],
        "source_continuation_edges":result["source_continuation_edges_enumerated"],
        "target_bytes":result["target_prefix_bytes"],
        "probability_lower_bound":result["probability_lower_bound"],
        "probability_upper_bound":result["probability_upper_bound"],
        "interval_width":result["bound_width"],
        "gpu1_lease_released":free,
        "aggregate_SHA256":sha(args.out/"BOUNDED_NATIVE_CONTINUATION_AGGREGATE.json"),
    },sort_keys=True),flush=True)

def struct_pack_ids(ids):
    import struct
    return struct.pack("<"+str(len(ids))+"I",*ids)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--source",type=Path,required=True)
    p.add_argument("--teacher-tokenizer",type=Path,required=True)
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--runtime",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())
if __name__=="__main__":main()
