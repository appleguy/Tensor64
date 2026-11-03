#!/usr/bin/env python3
"""SCO-396 one-shot fully resident post-trained Mellum2 teacher qualification.

Native Windows GPU1 only, canonical CAS lease, no inference service, no
standing model, no paid compute. Small official publisher Q8 Instruct GGUF.
Log model residency, memory and one direct answer. This does NOT yet export
full native logits, EOS continuation distributions or matched BF16 fidelity.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from urllib.request import urlopen

import gpu_projection as admission
from gpu2_mellum_ce_canary import verify_idle_ollama
from inspect_gguf_metadata import inspect as inspect_gguf

GPU_INDEX=1
GPU_UUID=admission.GPU_UUIDS[1]
EXPECTED_MODEL_BYTES=12925416096
EXPECTED_MODEL_SHA="273d13d353607111534c5c2beace7d89b8f0ebe259db56ee0878e5c5bb79e7a2"
RUNTIME_SHA_ZIPS={
    "llama-b12065-bin-win-cuda-12.4-x64.zip":"a4ef7d2d88c15c33a42ed7489b1bca680f70e131ce4afded9e3cbe549cf4e068",
    "cudart-llama-bin-win-cuda-12.4-x64.zip":"8c79a9b226de4b3cacfd1f83d24f962d0773be79f1e7b75c6af4ded7e32ae1d6",
}
PROMPT=("Please answer in one ordinary English sentence, without thinking or "
        "code: What did the Nintendo 64 Expansion Pak change?")
MAX_WALL_SECONDS=210

def now():
    return dt.datetime.now(dt.timezone.utc).isoformat()

def sha(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda:f.read(4<<20),b""):
            digest.update(block)
    return digest.hexdigest()

def get_idle_ollama_models():
    with urlopen("http://127.0.0.1:11434/api/ps",timeout=3) as r:
        models=json.loads(r.read(1<<16).decode("utf-8")).get("models")
    if not isinstance(models,list):
        raise RuntimeError("Unknown Ollama active model state")
    return models

def write_json_once(path,data):
    with path.open("x",encoding="utf-8") as f:
        json.dump(data,f,indent=2,sort_keys=True)
        f.write("\n")

def smi_gpu_zero():
    raw=subprocess.check_output(["nvidia-smi","-i","0",
       "--query-gpu=uuid,memory.used,utilization.gpu",
       "--format=csv,noheader,nounits"],text=True,timeout=12)
    return [v.strip() for v in raw.split(",")]

def verify_runtime(args):
    exe=args.runtime/"bin"/"llama-cli.exe"
    dll=args.runtime/"cudart"/"cudart64_12.dll"
    for p in (exe,dll):
        if not p.is_file():
            raise RuntimeError(f"Missing official extracted runtime file: {p}")
    if args.model.stat().st_size!=EXPECTED_MODEL_BYTES:
        raise RuntimeError("Pinned Mellum Q8 weight file size changed")
    metadata=inspect_gguf(args.model)
    if (metadata["metadata_scalars"].get("general.architecture")!="mellum" or
        metadata["metadata_scalars"].get("tokenizer.ggml.eos_token_id")!=28 or
        metadata["metadata_scalars"].get("mellum.expert_count")!=64 or
        metadata["metadata_scalars"].get("mellum.expert_used_count")!=8 or
        not any(t["name"]=="output.weight" and
                t["dimensions"]==[2304,98304] for t in
                metadata["named_head_and_embedding_tensors"])):
        raise RuntimeError("GGUF post-trained source/output-head shape changed")
    return exe,metadata

def live_process_safety(pid,admission_data):
    if admission_data.get("ollama_seen") and get_idle_ollama_models():
        raise RuntimeError("Ollama loaded a foreign model during teacher probe")
    busy,_=admission.other_compute_users()
    strangers=[row for row in busy
        if not (row.get("pid")==str(pid) and
                row.get("name")=="llama-cli.exe" and
                row.get("reported_allocation","").lower() in ("[n/a]","n/a"))]
    if strangers:
        raise RuntimeError(f"GPU1 foreign compute owner appeared: {strangers}")

def run(args):
    if os.name!="nt":
        raise RuntimeError("Native WRX80 Windows GPU1 only")
    if args.output_dir.exists():
        raise FileExistsError("Write-once teacher probe output exists")
    exe,metadata=verify_runtime(args)
    admission.GPU_INDEX=GPU_INDEX
    admission.GPU_UUID=GPU_UUID
    ollama=verify_idle_ollama()
    pre=admission.gpu_preflight()
    pre["idle_ollama_admission"]=ollama
    before_gpu0=smi_gpu_zero()
    holder=f"t64-sco396-gpu1-mellum-instruct-{os.getpid()}"
    admission.atomic_lease("free",holder,"single GPU1 post-trained teacher one-shot",
                           "SCO-396 Mellum Q8 Instruct no CPU/multiGPU model offload")
    child=None
    launched=False
    result=None
    failure=None
    runtime={}
    peak_mib=pre["gpu"]["memory_used_mib"]
    begun=time.monotonic()
    try:
        args.output_dir.mkdir(parents=True,mode=0o700)
        if not any(row.startswith(f"1\t{holder}\t") for row
                   in admission.LEASE.read_text(encoding="utf-8-sig").splitlines()):
            raise RuntimeError("GPU1 lease failed exact holder readback")
        state=admission.gpu_state()
        busy,_=admission.other_compute_users()
        if state["uuid"]!=GPU_UUID or busy or state["memory_used_mib"]>256:
            raise RuntimeError("GPU1 process, identity or headroom changed before launch")
        runtime_root=args.runtime
        env=os.environ.copy()
        env["PATH"]=str(runtime_root/"cudart")+";"+str(runtime_root/"bin")+";"+env["PATH"]
        env["CUDA_VISIBLE_DEVICES"]=GPU_UUID
        env["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"
        env["GGML_CUDA_ENABLE_UNIFIED_MEMORY"]="0"
        devices=subprocess.run([str(exe),"--list-devices"],env=env,
            capture_output=True,text=True,timeout=25,check=False)
        list_text=devices.stdout+"\n"+devices.stderr
        if devices.returncode!=0 or "CUDA0" not in list_text or "CUDA1" in list_text:
            raise RuntimeError("CUDA_VISIBLE_DEVICES must expose ONLY one CUDA0 target")
        ver=subprocess.run([str(exe),"--version"],env=env,
            capture_output=True,text=True,timeout=15,check=False)
        if ver.returncode!=0 or "12065" not in (ver.stdout+ver.stderr):
            raise RuntimeError("Official pinned llama.cpp b12065 version mismatch")
        runtime={
            "upstream_git_ref":"ggml-org/llama.cpp b12065 (ee17f293b)",
            "release_zip_sha256_from_official_GitHub_API":RUNTIME_SHA_ZIPS,
            "one_shot_cli_sha256":sha(exe),
            "device_listing":"\n".join(list_text.strip().splitlines()[-8:]),
            "binary_version":"\n".join((ver.stdout+ver.stderr).splitlines()[-4:]),
        }
        cmd=[
            str(exe),"--model",str(args.model),
            "--device","CUDA0","--main-gpu","0",
            "--split-mode","none","--fit","off",
            "--n-gpu-layers","99",
            "--ctx-size","512","--batch-size","128",
            "--ubatch-size","128",
            "--predict","48","--temp","0",
            "--single-turn","--no-display-prompt",
            "--simple-io","--no-warmup",
            "--log-verbosity","3","--log-file",str(args.output_dir/"LLAMA_BACKEND_INFO.log"),
            "--prompt",PROMPT,
        ]
        write_json_once(args.output_dir/"ADMISSION.json",{
            "schema":"t64-gpu1-mellum-Q8-admission-v1",
            "preflight":pre,
            "pinned_source_model_sha256_from_prior_publisher_verification":EXPECTED_MODEL_SHA,
            "model_file_size_bytes":EXPECTED_MODEL_BYTES,
            "gguf_tensor_count":metadata["tensor_count"],
            "output_head":"98,304 classes Q8_0",
            "model_architecture":"Mellum2 Instruct, 28 blocks, 64 experts, top8",
            "runtime":runtime,
            "gpu0_initial":before_gpu0,
            "exact_GPU1_CAS_holder":holder,
            "launch_argv_without_prompt":cmd[:-2]+["--prompt","<private bounded diagnostic>"],
            "not_teacher_KD_qualified":True,
            "utc":now(),
        })
        with (args.output_dir/"LLAMA_STDOUT_PRIVATE.txt").open("xb") as stdout, \
             (args.output_dir/"LLAMA_STDERR_PRIVATE.txt").open("xb") as stderr:
            child=subprocess.Popen(cmd,env=env,stdin=subprocess.DEVNULL,
                                   stdout=stdout,stderr=stderr)
            launched=True
            while child.poll() is None:
                if time.monotonic()-begun>MAX_WALL_SECONDS:
                    child.terminate()
                    try:child.wait(timeout=8)
                    except subprocess.TimeoutExpired:child.kill()
                    raise TimeoutError("Bounded one-shot model probe timed out")
                st=admission.gpu_state()
                if st["uuid"]!=GPU_UUID:
                    child.terminate()
                    raise RuntimeError("GPU1 UUID changed during probe")
                peak_mib=max(peak_mib,st["memory_used_mib"])
                live_process_safety(child.pid,ollama)
                time.sleep(1.0)
            exit_code=child.returncode
        output_bytes=(args.output_dir/"LLAMA_STDOUT_PRIVATE.txt").stat().st_size
        stderr_path=args.output_dir/"LLAMA_STDERR_PRIVATE.txt"
        backend_path=args.output_dir/"LLAMA_BACKEND_INFO.log"
        backend_logs=backend_path.read_text(encoding="utf-8",errors="replace") if backend_path.is_file() else ""
        logs=stderr_path.read_text(encoding="utf-8",errors="replace")+"\n"+backend_logs
        stdout_text=(args.output_dir/"LLAMA_STDOUT_PRIVATE.txt").read_text(
              encoding="utf-8",errors="replace")
        offload=re.findall(r"offloaded\s+(\d+)\s*/\s*(\d+)\s+layers",logs,re.I)
        cuda_buffers=[line.strip() for line in logs.splitlines()
                      if "CUDA0" in line and ("buffer size" in line.lower() or
                            "offloaded" in line.lower())]
        errors=[line.strip()[:260] for line in logs.splitlines()
                if re.search(r"(error|unsupported architecture|failed to load|out of memory)",line,re.I)]
        result={
          "schema":"t64-gpu1-mellum-Q8-real-posttrained-probe-v1",
          "hardware":"WRX80 native Windows, exclusive GPU1 only",
          "pinned_GGUF_SHA256":EXPECTED_MODEL_SHA,
          "original_GGUF_bytes":EXPECTED_MODEL_BYTES,
          "llama_cpp_release":"b12065",
          "process_exit_code":exit_code,
          "observed_peak_GPU1_memory_mib":peak_mib,
          "initial_GPU1_memory_mib":pre["gpu"]["memory_used_mib"],
          "observed_GPU1_memory_delta_mib":peak_mib-pre["gpu"]["memory_used_mib"],
          "offloaded_layer_log_matches":offload,
          "cuda_buffer_log_lines":cuda_buffers[-15:],
          "diagnostic_errors":errors[-12:],
          "stdout_bytes":output_bytes,
          "stdout_sha256":sha(args.output_dir/"LLAMA_STDOUT_PRIVATE.txt"),
          "stderr_sha256":sha(stderr_path),
          "backend_info_log_sha256":sha(backend_path) if backend_path.is_file() else None,
          "backend_info_log_bytes":backend_path.stat().st_size if backend_path.is_file() else 0,
          "stdout_was_nonempty":bool(stdout_text.strip()),
          "runtime":runtime,
          "metadata":{k:v for k,v in metadata["metadata_scalars"].items()
                      if k in ("general.architecture","general.name",
                              "mellum.expert_count","mellum.expert_used_count",
                              "tokenizer.ggml.bos_token_id","tokenizer.ggml.eos_token_id")},
          "full_native_98304_logit_distribution_captured":False,
          "source_specific_conditional_BPM_EOT_qualified":False,
          "independent_BF16_vs_Q8_quant_fidelity_verified":False,
          "source_freeform_output_is_private":True,
          "persistent_inference_service_started":False,
          "one_shot_embedded_loopback_listener_observed":bool(re.search(
              r"listening on http://127\.0\.0\.1:\d+",logs)),
          "model_weights_changed":False,
          "GPU2_CE_job_interfered":False,
          "utc":now(),
          "wall_seconds":round(time.monotonic()-begun,3),
        }
    except BaseException as e:
        failure={"type":type(e).__name__,"message":str(e)[:500],
                 "utc":now(),"llama_cli_spawned":launched}
        if child is not None and child.poll() is None:
            child.terminate()
            try:child.wait(timeout=8)
            except subprocess.TimeoutExpired:child.kill()
    finally:
        admission.atomic_lease(holder,"free","SCO-396 GPU1 teacher one-shot finished","")
    after_gpu0=smi_gpu_zero()
    after_gpu1=admission.gpu_state()
    lease_free=any(row.startswith("1\tfree\t") for row
                   in admission.LEASE.read_text(encoding="utf-8-sig").splitlines())
    if not lease_free:
        raise RuntimeError("GPU1 lease cleanup failed readback")
    if result is not None:
        result["after_GPU1_state"]=after_gpu1
        result["after_GPU0_state"]=after_gpu0
        result["exclusive_GPU1_lease_released_and_verified"]=lease_free
        write_json_once(args.output_dir/"TEACHER_PROBE_RESULT.json",result)
        receipt=args.output_dir/"TEACHER_PROBE_RESULT.json"
        print("MELLUM_GPU1_TEACHER_PROBE_FINISHED",json.dumps({
            "exit_code":result["process_exit_code"],
            "peak_gpu1_mib":peak_mib,
            "offloaded_layers":result["offloaded_layer_log_matches"],
            "stdout_nonempty":result["stdout_was_nonempty"],
            "receipt_sha256":sha(receipt),
        },sort_keys=True),flush=True)
        if result["process_exit_code"]!=0:
            raise RuntimeError("Pinned Mellum CLI returned nonzero; see private result")
    else:
        write_json_once(args.output_dir/"TEACHER_PROBE_FAILURE.json",{
            "schema":"t64-gpu1-mellum-Q8-attempt-failure-v1",
            "failure":failure,"runtime":runtime,
            "peak_gpu1_mib":peak_mib,
            "gpu1_lease_released":lease_free,
            "gpu0_state_after":after_gpu0,
        })
        raise RuntimeError(f"GPU1 teacher probe stopped: {failure}")

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--model",required=True,type=Path)
    parser.add_argument("--runtime",required=True,type=Path)
    parser.add_argument("--output-dir",required=True,type=Path)
    run(parser.parse_args())

if __name__=="__main__":
    main()
