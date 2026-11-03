#!/usr/bin/env python3
"""SCO-396 one-shot Mellum2 GPU1 full-native-head logprob qualification.

Only 127.0.0.1 with a per-run random API key, no persistent inference service.
Uses canonical GPU1 CAS lease, independent GPU0 isolation, explicit cleanup.
The n_probs=98304 request is VALIDATED; never infer complete mass from top-K.
No student KD, teacher map, on-console bridge or model weights are changed.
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
import struct
import subprocess
import time
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError

import gpu_projection as admission
from gpu2_mellum_ce_canary import verify_idle_ollama
from inspect_gguf_metadata import inspect as inspect_gguf
from gpu1_mellum_teacher_probe import GPU_UUID, EXPECTED_MODEL_SHA, EXPECTED_MODEL_BYTES

WIDTH=98304
EOS=28
PORT=19585
MAX_RUNTIME_SECONDS=190
FULL_REQUEST_SECONDS=80
PROMPT="User: What does the Nintendo 64 Expansion Pak do?\nAssistant:"
ANSWER_PROMPT="User: Name one useful property of the Nintendo 64 Expansion Pak in a short English sentence.\nAssistant:"

def now(): return dt.datetime.now(dt.timezone.utc).isoformat()

def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(4<<20), b""):h.update(b)
    return h.hexdigest()

def write_once(path,value):
    with Path(path).open("x",encoding="utf-8") as out:
        json.dump(value,out,indent=2,sort_keys=True,allow_nan=False)
        out.write("\n")

def port_free():
    with socket.socket(socket.AF_INET,socket.SOCK_STREAM) as sock:
        sock.settimeout(1)
        return sock.connect_ex(("127.0.0.1",PORT))!=0

def api(path,key,payload=None,timeout=10):
    url=f"http://127.0.0.1:{PORT}{path}"
    body=None if payload is None else json.dumps(payload,ensure_ascii=False).encode("utf-8")
    headers={"Authorization":"Bearer "+key}
    if body is not None:headers["Content-Type"]="application/json"
    req=Request(url,headers=headers,data=body,method="POST" if body is not None else "GET")
    with urlopen(req,timeout=timeout) as resp:
        raw=resp.read(85*1048576+1)
    if len(raw)>85*1048576:raise RuntimeError("HTTP response exceeds bounded 85 MiB")
    return json.loads(raw.decode("utf-8")),raw

def extract_probs(doc):
    probs=doc.get("completion_probabilities")
    if probs is None:probs=doc.get("probs")
    if not isinstance(probs,list) or len(probs)!=1:
        raise RuntimeError("Expected one token's native probability sample")
    row=probs[0]
    top=row.get("top_logprobs",row.get("top_probs"))
    if not isinstance(top,list):
        raise RuntimeError("No native top_logprobs array")
    return row,top

def numerical_audit(top):
    ids=[]
    finite=[]
    logp={}
    for t in top:
        idx=t.get("id")
        v=t.get("logprob")
        if type(idx) is not int or not 0<=idx<WIDTH:
            raise RuntimeError(f"Invalid model vocab class ID: {idx}")
        if idx in logp:raise RuntimeError("Duplicate original teacher token ID")
        if v is None: v=float("-inf")
        if type(v) not in (int,float) or math.isnan(v):
            raise RuntimeError("Non-numeric teacher native logprob")
        if v>1e-5:raise RuntimeError("Positive log-probability >0")
        ids.append(idx)
        logp[idx]=float(v)
        if math.isfinite(v):finite.append(v)
    counts=len(logp)
    good=counts==WIDTH and min(ids)==0 and max(ids)==WIDTH-1
    probs=[math.exp(v) if v>-745 else 0.0 for v in logp.values()]
    mass=math.fsum(probs)
    if not (0<mass<=1.001):
        raise RuntimeError("Actual full-head logprob probability sum invalid")
    ranked=sorted(logp, key=lambda k:logp[k],reverse=True)
    audit={
        "token_class_records":counts,
        "native_width_declared":WIDTH,
        "ids_cover_all_0_to_98303":good,
        "finite_logprob_entries":len(finite),
        "negative_infinite_logprob_entries":counts-len(finite),
        "observed_mass_without_residual_normalization":round(mass,12),
        "explicit_unreturned_probability_residual_estimate":round(max(0.,1-mass),12),
        "eos28_in_array":EOS in logp,
        "eos28_probability_unadjusted":math.exp(logp[EOS]) if EOS in logp and logp[EOS]>-745 else 0.,
        "eos28_logprob":logp.get(EOS),
        "top_10_native_ids":[int(k) for k in ranked[:10]],
        "full_mass_proven":good and abs(mass-1.0)<2e-4,
        "original_logits_not_directly_captured":True,
        "native_pre_sampling_logprobabilities":True,
    }
    return audit,logp

def verify_live_owners(pid,ollama):
    if ollama.get("ollama_seen"):
        with urlopen("http://127.0.0.1:11434/api/ps",timeout=2) as r:
            loaded=json.loads(r.read(65536).decode()).get("models")
        if loaded!=[]:raise RuntimeError("Foreign Ollama model began using GPU")
    busy,_=admission.other_compute_users()
    foreign=[x for x in busy if not
             (x.get("pid")==str(pid) and x.get("name")=="llama-server.exe" and
              x.get("reported_allocation","").lower() in ("[n/a]","n/a"))]
    if foreign:raise RuntimeError(f"Other GPU1 compute users: {foreign}")

def run(args):
    if os.name!="nt":raise RuntimeError("Native Windows required")
    if args.out.exists():raise FileExistsError("Write-once output already exists")
    if args.model.stat().st_size!=EXPECTED_MODEL_BYTES:
        raise RuntimeError("Mellum original model length drift")
    meta=inspect_gguf(args.model)
    info=meta["metadata_scalars"]
    if (info.get("general.architecture")!="mellum" or
        info.get("tokenizer.ggml.eos_token_id")!=EOS or
        not any(t["name"]=="output.weight" and t["dimensions"]==[2304,WIDTH]
          for t in meta["named_head_and_embedding_tensors"])):
        raise RuntimeError("Source model/98,304 original head metadata mismatch")
    runtime_exe=args.runtime/"bin"/"llama-server.exe"
    if not runtime_exe.is_file():raise RuntimeError("Pinned official standalone server missing")
    if not port_free():raise RuntimeError("Loopback port already used; do not attach to foreign service")
    admission.GPU_INDEX=1
    admission.GPU_UUID=GPU_UUID
    ollama=verify_idle_ollama()
    pre=admission.gpu_preflight()
    pre["idle_ollama"]=ollama
    holder=f"t64-sco396-gpu1-native98k-{os.getpid()}"
    admission.atomic_lease("free",holder,"one-shot complete Mellum native source probability audit",
                           "SCO-396 independent GPU1 teacher-native 98304-way")
    child=None
    token=secrets.token_urlsafe(32)
    output={}
    error=None
    start=time.monotonic()
    peak=pre["gpu"]["memory_used_mib"]
    try:
        args.out.mkdir(mode=0o700,parents=True)
        if not any(x.startswith(f"1\t{holder}\t") for x in
                   admission.LEASE.read_text(encoding="utf-8-sig").splitlines()):
            raise RuntimeError("GPU1 exact CAS holder lost")
        state=admission.gpu_state()
        busy,_=admission.other_compute_users()
        if state["uuid"]!=GPU_UUID or busy or state["memory_used_mib"]>256:
            raise RuntimeError("GPU1 not uniquely available after CAS")
        env=os.environ.copy()
        env["PATH"]=str(args.runtime/"cudart")+";"+str(args.runtime/"bin")+";"+env["PATH"]
        env["CUDA_VISIBLE_DEVICES"]=GPU_UUID
        env["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"
        env["GGML_CUDA_ENABLE_UNIFIED_MEMORY"]="0"
        cmd=[
          str(runtime_exe),"--model",str(args.model),
          "--offline","--host","127.0.0.1","--port",str(PORT),
          "--api-key",token,"--no-webui",
          "--device","CUDA0","--main-gpu","0","--split-mode","none",
          "--fit","off","--n-gpu-layers","99","--n-cpu-moe","0",
          "--override-tensor",r"token_embd\.weight=CUDA0",
          "--ctx-size","512","--parallel","1",
          "--batch-size","128","--ubatch-size","128",
          "--no-warmup","--log-verbosity","4",
          "--log-file",str(args.out/"LLAMA_PRIVATE_BACKEND.log"),
        ]
        with (args.out/"ONE_SHOT_STDOUT.log").open("xb") as stdout, \
             (args.out/"ONE_SHOT_STDERR.log").open("xb") as stderr:
            child=subprocess.Popen(cmd,env=env,stdin=subprocess.DEVNULL,
                                   stdout=stdout,stderr=stderr)
            ready=False
            while time.monotonic()-start<80:
                if child.poll() is not None:
                    raise RuntimeError(f"Server quit during model load: rc={child.returncode}")
                try:
                    reply,_=api("/health",token,timeout=1)
                    if reply.get("status")=="ok":
                        ready=True
                        break
                except (URLError,HTTPError,TimeoutError,ConnectionError):
                    pass
                time.sleep(.5)
            if not ready:raise TimeoutError("One-shot model not ready after 80s")
            state=admission.gpu_state()
            peak=max(peak,state["memory_used_mib"])
            if state["uuid"]!=GPU_UUID or state["memory_free_mib"]<2048:
                raise RuntimeError("GPU1 physical memory margin/identity failed")
            verify_live_owners(child.pid,ollama)
            # Independent original-tokenizer proof, before any probability claim.
            eos_decoded,_=api("/detokenize",token,
                         {"tokens":[EOS],"render_special":True},timeout=15)
            template,_=api("/apply-template",token,{"messages":[
                {"role":"user","content":"What does the Nintendo 64 Expansion Pak do?"}
            ]},timeout=15)
            official_prompt=template.get("prompt")
            if not isinstance(official_prompt,str) or not official_prompt:
                raise RuntimeError("Official native chat template unavailable")
            (args.out/"OFFICIAL_PROMPT_PRIVATE.txt").write_text(
                official_prompt,encoding="utf-8")
            toks,_=api("/tokenize",token,{
                "content":official_prompt,"parse_special":True,
                "add_special":False},timeout=15)
            prompt_ids=toks.get("tokens")
            if not isinstance(prompt_ids,list) or not prompt_ids:
                raise RuntimeError("Native teacher prompt tokenization missing")
            base={"prompt":official_prompt,"n_predict":1,
                  "n_probs":8,"temperature":-1.0,
                  "samplers":["temperature"],"top_k":0,"top_p":1.0,
                  "min_p":0.0,"post_sampling_probs":False,
                  "cache_prompt":False,"stream":False,"return_tokens":True,
                  "seed":20261103}
            small,_=api("/completion",token,base,timeout=30)
            small_item,small_top=extract_probs(small)
            if len(small_top)!=8:raise RuntimeError(f"Small n_probs sanity size {len(small_top)}")
            verify_live_owners(child.pid,ollama)
            full_req=dict(base)
            full_req["n_probs"]=WIDTH
            t=time.monotonic()
            full,raw=api("/completion",token,full_req,timeout=80)
            full_request_s=round(time.monotonic()-t,3)
            one,top=extract_probs(full)
            numbers,logps=numerical_audit(top)
            # Store full original-index logprob array, never a top-K-renormalized target.
            rawpath=args.out/"FULL_HEAD_NATIVE_RESPONSE_PRIVATE.json"
            with rawpath.open("xb") as f:f.write(raw)
            binary=args.out/"FULL_HEAD_LOGP_98304_PRIVATE.f32le"
            with binary.open("xb") as f:
                f.write(struct.pack("<"+str(WIDTH)+"f",*(
                    logps.get(i,float("-inf")) for i in range(WIDTH))))
            if numbers["full_mass_proven"] and binary.stat().st_size!=WIDTH*4:
                raise RuntimeError("Complete-head binary incorrectly sized")
            state=admission.gpu_state()
            peak=max(peak,state["memory_used_mib"])
            verify_live_owners(child.pid,ollama)
            # Native source EOS test: do not claim EOS from a hit of the max n_predict.
            answer_template,_=api("/apply-template",token,{"messages":[
                {"role":"user","content":
                    "Name one useful property of the Nintendo 64 Expansion Pak in a short English sentence."}
            ]},timeout=15)
            official_answer_prompt=answer_template.get("prompt")
            if not isinstance(official_answer_prompt,str) or not official_answer_prompt:
                raise RuntimeError("Official native assistant answer template missing")
            (args.out/"OFFICIAL_ANSWER_PROMPT_PRIVATE.txt").write_text(
                official_answer_prompt,encoding="utf-8")
            answer,answer_bytes=api("/completion",token,
                {"prompt":official_answer_prompt,"n_predict":96,"temperature":0.0,
                 "cache_prompt":False,"stream":False,"return_tokens":True,
                 "seed":20261103},timeout=45)
            with (args.out/"ANSWER_RESPONSE_PRIVATE.json").open("xb") as f:f.write(answer_bytes)
            output={
              "schema":"t64-sco396-gpu1-mellum-official-template-full-native-head-v2",
              "official_chat_template_used":True,
              "official_prompt_sha256":sha(args.out/"OFFICIAL_PROMPT_PRIVATE.txt"),
              "official_answer_prompt_sha256":sha(args.out/"OFFICIAL_ANSWER_PROMPT_PRIVATE.txt"),
              "native_role_markers_present":"<|im_start|>" in official_prompt,
              "host":"WRX80 native Windows GPU1 RTX4090",
              "model":"Mellum2-12B-A2.5B-Instruct-Q8_0",
              "model_original_previous_SHA256":EXPECTED_MODEL_SHA,
              "model_fresh_full_hash_computed":False,
              "model_length_bytes":EXPECTED_MODEL_BYTES,
              "runtime_release":"ggml-org/llama.cpp b12065 CUDA12.4",
              "runtime_exe_sha256":sha(runtime_exe),
              "source_original_EOS_id":EOS,
              "eos_detokenize_result":eos_decoded,
              "native_prompt_token_count":len(prompt_ids),
              "native_prompt_ids_sha256":hashlib.sha256(
                  struct.pack("<"+str(len(prompt_ids))+"I",*prompt_ids)).hexdigest(),
              "tiny_n_probs_sanity_count":len(small_top),
              "fullhead":numbers,
              "full_request_wall_s":full_request_s,
              "fullhead_response_bytes":len(raw),
              "fullhead_response_sha256":sha(rawpath),
              "fullhead_original_index_f32le_sha256":sha(binary),
              "answer_stop_type":answer.get("stop_type"),
              "answer_generated_token_count":len(answer.get("tokens",[])),
              "answer_native_EOS28_was_emitted":EOS in answer.get("tokens",[]),
              "answer_response_sha256":sha(args.out/"ANSWER_RESPONSE_PRIVATE.json"),
              "answer_contains_text":bool(answer.get("content","").strip()),
              "no_teacher_to_student_mapping_in_runtime":True,
              "all_layers_and_experts_on_GPU_verified_from_backend_logs":False,
              "Q8_v_BF16_fidelity_independently_proven":False,
              "full_probabilities_valid_for_KD":numbers["full_mass_proven"],
              "GPU1_peak_used_mib":peak,
              "GPU1_initial_used_mib":pre["gpu"]["memory_used_mib"],
              "GPU1_last_used_mib":state["memory_used_mib"],
              "gpu0_untouched":True,"GPU2_untouched":True,
              "private_one_shot_only":True,
              "started_at_utc":now(),"wall_elapsed_s":round(time.monotonic()-start,2),
            }
    except BaseException as exc:
        error={"type":type(exc).__name__,"message":str(exc)[:1000],"utc":now()}
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            try:child.wait(timeout=12)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait(timeout=5)
        admission.atomic_lease(holder,"free","SCO-396 full native-head probe finished","")
    free=any(x.startswith("1\tfree\t") for x in
             admission.LEASE.read_text(encoding="utf-8-sig").splitlines())
    closed=port_free()
    if not free or not closed:
        raise RuntimeError(f"Cleanup incomplete: gpu1_lease_free={free} port_closed={closed}")
    if error is not None:
        write_once(args.out/"FAILED_SOURCE_ONLY_PROBE.json",{
            "schema":"t64-native98k-failure-v1","error":error,
            "gpu1_lease_released":free,"loopback_endpoint_closed":closed,
            "runtime_process_exit":None if child is None else child.returncode,
            "no_accepted_KD_targets":True})
        raise RuntimeError("Native 98K probe incomplete: "+str(error))
    output["gpu1_lease_released"]=free
    output["temporary_loopback_closed"]=closed
    backend_log=(args.out/"LLAMA_PRIVATE_BACKEND.log").read_text(
        encoding="utf-8",errors="replace")
    offload=re.search(r"offloaded\s+(\d+)\s*/\s*(\d+)\s+layers to GPU",backend_log)
    gpu_buffer=re.search(r"CUDA0 model buffer size\s*=\s*([\d.]+)\s+MiB",backend_log)
    cpu_model_buffers=[
        {"type":kind,"mib":float(amount)}
        for kind,amount in re.findall(
           r"(CPU_Mapped|CPU) model buffer size\s*=\s*([\d.]+)\s+MiB",
           backend_log)]
    cpu_model_mib=sum(x["mib"] for x in cpu_model_buffers)
    full_offload=bool(offload and
                     int(offload.group(1))==int(offload.group(2))==29)
    output.update({
      "backend_model_offload_log":offload.group(0) if offload else None,
      "model_cuda0_buffer_mib":float(gpu_buffer.group(1)) if gpu_buffer else None,
      "model_cpu_buffers_mib":cpu_model_buffers,
      "model_cpu_buffer_total_mib":cpu_model_mib,
      "all_layers_and_experts_on_GPU_verified_from_backend_logs":
           bool(full_offload and gpu_buffer and
                float(gpu_buffer.group(1))>12000 and cpu_model_mib<1.0),
      "original_embedding_tensor_explicit_cuda_override":True,
      "backend_log_sha256":sha(args.out/"LLAMA_PRIVATE_BACKEND.log"),
      "backend_GPU_placement_not_independent_quant_fidelity_proof":True,
    })
    write_once(args.out/"FULLHEAD_PROBE_RESULT.json",output)
    print("MELLUM_GPU1_NATIVE98K_PROBE",json.dumps({
        "token_records":output["fullhead"]["token_class_records"],
        "complete_full_native_head":output["fullhead"]["full_mass_proven"],
        "sum_probability":output["fullhead"]["observed_mass_without_residual_normalization"],
        "eos_prob":output["fullhead"]["eos28_probability_unadjusted"],
        "answer_stop_type":output["answer_stop_type"],
        "GPU1_peak_mib":peak,
        "result_sha256":sha(args.out/"FULLHEAD_PROBE_RESULT.json"),
        "elapsed_s":output["wall_elapsed_s"]},sort_keys=True),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--model",type=Path,required=True)
    p.add_argument("--runtime",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    run(p.parse_args())

if __name__=="__main__":main()
