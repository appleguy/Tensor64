#!/usr/bin/env python3
"""One-shot WRX80 GPU2 full-native-head synthetic probability projection.

No teacher model load or standing inference. Explicit native-head residual
bucket, student PAD/EOS held at zero, CPU oracle, documented GPU admission.
Reuses the *canonical* Windows exclusive-file CAS lease protocol from Tensor64.
"""
from __future__ import annotations

import argparse
import csv
import ctypes
from ctypes import wintypes
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

GPU_INDEX=2
GPU_UUID="GPU-67dee5f9-d668-a5de-60c4-44fc348051f3"
LEASE=Path(r"\\10.77.0.2\NVM\AI_Agent_Runtime\state\wrx80\gpu-lease.tsv")
STATUS_FILE="GPU_SYNTHETIC_PROJECTION.json"
STUDENT_WIDTH=16384
RESIDUAL=16384
KNOWN_EVENT_RECORDS={1284608,1284691,1284957}
EXPECTED_SOURCE_HEADS={"Mellum2":98304,"Gemma4":262144,"Xing4":131072}

def now():return dt.datetime.now(dt.timezone.utc).isoformat()
def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()
def smi(*args):
    p=subprocess.run(["nvidia-smi",*args],capture_output=True,text=True,timeout=15,check=True)
    return p.stdout.strip()
def gpu_state():
    fields=[v.strip() for v in smi("-i",str(GPU_INDEX),
      "--query-gpu=uuid,memory.used,memory.free,utilization.gpu,temperature.gpu,power.limit",
      "--format=csv,noheader,nounits").split(",")]
    if len(fields)!=6:raise RuntimeError("GPU state shape invalid")
    return {"uuid":fields[0],"memory_used_mib":int(fields[1]),
      "memory_free_mib":int(fields[2]),"utilization":int(fields[3]),
      "temperature_c":int(fields[4]),"power_limit_w":float(fields[5])}
def query_fatal_events():
    # Identical event categories and the EXACT known record-ID exclusions
    # observed in the existing Tensor64 WRX supervisor. Do not broaden them.
    ps=(
      '$x="*[System[TimeCreated[timediff(@SystemTime) <= 86400000] and '
      "((Provider[@Name='Microsoft-Windows-WHEA-Logger'] and "
      "(Level=1 or Level=2 or EventID=18 or EventID=20 or EventID=46)) or "
      "(Provider[@Name='Display'] and EventID=4101) or "
      "(Provider[@Name='nvlddmkm'] and (Level=1 or Level=2)))]]\"; "
      '$e=@();try{$e=@(Get-WinEvent -LogName System -FilterXPath $x -MaxEvents 100 -ErrorAction Stop)}'
      'catch{if($_.FullyQualifiedErrorId -notlike "*NoMatchingEventsFound*"){throw}};'
      '$r=@($e|Select-Object RecordId,ProviderName,Id,Level);$r|ConvertTo-Json -Compress -Depth 3'
    )
    result=subprocess.run(["pwsh","-NoLogo","-NoProfile","-NonInteractive","-Command",ps],
         capture_output=True,text=True,timeout=30,check=True)
    output=result.stdout.strip()
    if not output:return []
    data=json.loads(output)
    if isinstance(data,dict):data=[data]
    if not isinstance(data,list):raise RuntimeError("Windows event audit invalid")
    observed=[]
    for event in data:
        row={"record_id":int(event["RecordId"]),"provider":event["ProviderName"],
             "event_id":int(event["Id"]),"level":int(event["Level"])}
        if not(row["record_id"] in KNOWN_EVENT_RECORDS and row["provider"]=="nvlddmkm"
            and row["event_id"]==153 and row["level"]==2):
            raise RuntimeError("Unreviewed WHEA/driver event. GPU work not admitted.")
        observed.append(row)
    return observed

def gpu_preflight():
    if os.name!="nt":raise RuntimeError("GPU job must run natively on Windows")
    for dir in (Path(r"T:\z-scratch\t64q1\queue\pending"),Path(r"T:\z-scratch\t64q1\queue\running")):
        if not dir.is_dir() or next(dir.iterdir(),None) is not None:
            raise RuntimeError("Tensor64 active queue nonempty/unreadable")
    if Path(r"E:\Tensor64\runs\PAUSE_ALL").exists():
        raise RuntimeError("PAUSE_ALL active")
    if shutil.disk_usage("E:\\").free<20*(1<<30):
        raise RuntimeError("E: reserve floor failed")
    state=gpu_state()
    if state["uuid"]!=GPU_UUID or state["memory_used_mib"]>256 or \
       state["memory_free_mib"]<8*1024 or state["utilization"]>5 or \
       state["temperature_c"]>65:
        raise RuntimeError("GPU2 identity/idle/headroom/thermal check failed")
    rows=list(csv.reader(smi("-i",str(GPU_INDEX),
       "--query-compute-apps=gpu_uuid,pid,process_name",
       "--format=csv,noheader").splitlines()))
    if any(row and row[0].strip()==GPU_UUID for row in rows):
        raise RuntimeError("GPU2 already has compute users")
    fatal=query_fatal_events()
    return {"utc":now(),"gpu":state,"known_only_excluded_events":fatal,
            "gpu_queue_empty":True,"pause_absent":True,
            "e_free_gib":round(shutil.disk_usage("E:\\").free/(1<<30),2)}

def atomic_lease(expected:str,next_holder:str,notes:str,purpose:str):
    import msvcrt
    kernel=ctypes.WinDLL("kernel32",use_last_error=True)
    kernel.CreateFileW.argtypes=[wintypes.LPCWSTR,wintypes.DWORD,wintypes.DWORD,
       wintypes.LPVOID,wintypes.DWORD,wintypes.DWORD,wintypes.HANDLE]
    kernel.CreateFileW.restype=wintypes.HANDLE
    # Exclusive handle prevents simultaneous owners modifying same canonical lease.
    handle=kernel.CreateFileW(str(LEASE),0xC0000000,0,None,3,0x80,None)
    if handle in (None,ctypes.c_void_p(-1).value):
        raise ctypes.WinError(ctypes.get_last_error())
    fd=msvcrt.open_osfhandle(handle,os.O_RDWR|os.O_BINARY)
    with os.fdopen(fd,"r+b",buffering=0) as f:
        original=f.read().decode("utf-8-sig").splitlines()
        matches=[i for i,line in enumerate(original) if line.split("\t")[0]==str(GPU_INDEX)]
        if len(matches)!=1:raise RuntimeError("Canonical GPU2 lease row invalid")
        i=matches[0]
        prior=original[i].split("\t")
        if len(prior)!=5 or prior[1]!=expected:
            raise RuntimeError("Canonical lease CAS mismatch; no GPU launch")
        original[i]="\t".join([str(GPU_INDEX),next_holder,
              purpose if next_holder!="free" else "",now(),notes])
        f.seek(0);f.truncate(0)
        f.write(("\n".join(original)+"\n").encode("utf-8"))
        f.flush();os.fsync(f.fileno())
    readback=LEASE.read_text(encoding="utf-8-sig").splitlines()
    if sum(line.startswith(f"{GPU_INDEX}\t{next_holder}\t") for line in readback)!=1:
        raise RuntimeError("Canonical lease readback mismatch")

def projection_case(torch,map_ids,device,model,temp,seed):
    width=len(map_ids)
    gen=torch.Generator(device=device)
    gen.manual_seed(seed)
    logits=torch.randn(width,device=device,generator=gen,dtype=torch.float32)*2.7
    mapping=torch.tensor(map_ids,device=device,dtype=torch.long)
    values=torch.nn.functional.softmax(logits/temp,dim=0)
    torch.cuda.synchronize()
    t0=time.perf_counter()
    projected=torch.zeros(STUDENT_WIDTH+1,device=device,dtype=torch.float64)
    projected.scatter_add_(0,mapping,values.double())
    torch.cuda.synchronize()
    wall_ms=(time.perf_counter()-t0)*1000
    cpu=torch.bincount(mapping.cpu(),weights=values.double().cpu(),
                        minlength=STUDENT_WIDTH+1)
    err=(projected.cpu()-cpu).abs()
    max_error=float(err.max().item())
    mass=float(projected.sum().item())
    residue=float(projected[RESIDUAL].item())
    eos=float(projected[0].item());pad=float(projected[1].item())
    if abs(mass-1.0)>1e-6 or max_error>1e-8 or eos or pad or residue<=0:
        raise RuntimeError("Full-head CUDA projection or CPU oracle failed")
    return {"model":model,"width":width,"temp":temp,"seed":seed,
       "cuda_wall_ms":round(wall_ms,3),
       "max_abs_error_vs_cpu":max_error,
       "total_normalized_mass":mass,
       "residual_mass_including_source_controls":residue,
       "eos0_unqualified":eos,"pad1":pad}

def run(maps_dir:Path,output:Path):
    if output.exists():raise FileExistsError("Refuse overwriting GPU experiment receipt")
    maps=json.loads((maps_dir/"AGGREGATE.json").read_text(encoding="utf-8"))
    if set(maps["models"])!=set(EXPECTED_SOURCE_HEADS) or maps["real_teacher_logits_used"]:
        raise RuntimeError("Source mapping not correct research-only aggregate")
    pre=gpu_preflight()
    holder="t64-sco396-tokenizer-lab-synthetic-"+str(os.getpid())
    atomic_lease("free",holder,"bounded WRX native CUDA full-head synthetic mass oracle",
                "SCO-396 tokenizer full-head math; no model inference")
    try:
        # Second admission readback after acquiring canonical lease.
        if not any(line.startswith(f"{GPU_INDEX}\t{holder}\t")
                for line in LEASE.read_text(encoding="utf-8-sig").splitlines()):
            raise RuntimeError("Lost canonical lease before GPU start")
        state=gpu_state()
        if state["uuid"]!=GPU_UUID or state["memory_used_mib"]>256:
            raise RuntimeError("GPU occupied between admission and CUDA import")
        os.environ["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"
        os.environ["CUDA_VISIBLE_DEVICES"]=GPU_UUID
        import torch
        if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
            raise RuntimeError("GPU2 visible CUDA device not one")
        torch.cuda.set_per_process_memory_fraction(0.08,device=0)
        props=torch.cuda.get_device_properties(0)
        results=[]
        for model,expected_width in EXPECTED_SOURCE_HEADS.items():
            mapfile=maps_dir/(model+"_PRIVATE_FULL_NATIVE_HEAD_MAP_V1.json")
            if sha(mapfile)!=maps["models"][model]["mapping_sha256"]:
                raise RuntimeError("Private native map SHA drift")
            record=json.loads(mapfile.read_text())
            ids=record["native_to_student_or_residual"]
            if len(ids)!=expected_width or any(v<2 or v>RESIDUAL for v in ids):
                raise RuntimeError("Unsafe original full native ID map")
            for temp in (0.7,1.0,2.0):
                for trial in range(2):
                    results.append(projection_case(torch,ids,"cuda",model,temp,
                            seed=20261102+trial+expected_width))
        receipt={"schema":"t64-synthetic-native-head-cuda-v1",
          "source_pins":{k:v["mapping_sha256"] for k,v in maps["models"].items()},
          "host":"WRX80 native Windows","gpu_index":GPU_INDEX,
          "gpu_uuid":GPU_UUID,"gpu_name":props.name,"cuda_version":torch.version.cuda,
          "torch_version":torch.__version__,
          "run_started_at_utc":pre["utc"],"run_finished_at_utc":now(),
          "preflight":pre,"post_gpu_state_before_lease_release":gpu_state(),
          "torch_peak_reserved_mib":round(torch.cuda.max_memory_reserved()/1048576,2),
          "cases":results,"comparisons_passed":len(results),
          "teacher_weights_loaded":False,"real_native_logits_used":False,
          "student_embedding_head_trained":False,"no_standing_inference_reservation":True,
          "source_specials_residual_not_EOS":True,
          "reliable_conclusion":"CUDA full-head source-to-student mass math tested with synthetic logits only; no real teacher distillation quality."}
        output.write_text(json.dumps(receipt,sort_keys=True,indent=2)+"\n",encoding="utf-8")
        print("GPU_SYNTHETIC_PROJECTION_OK",json.dumps({
            "cases":len(results),"max_error":max(v["max_abs_error_vs_cpu"] for v in results),
            "gpu":props.name,"peak_reserved_mib":receipt["torch_peak_reserved_mib"],
            "sha256":sha(output)},sort_keys=True),flush=True)
    finally:
        atomic_lease(holder,"free","SCO-396 tokenizer synthetic CUDA projection finished; original GPUs retained","")

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--maps",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    run(args.maps,args.output)
