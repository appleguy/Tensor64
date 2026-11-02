#!/usr/bin/env python3
"""Source-qualified post-trained BF16 C1 reference experiment on dedicated WRX GPU2.

Parent uses exclusive CAS GPU2 canonical lease and full rolling 24h hardware
event query before CUDA. Child independently proves matching lease holder,
GPU UUID, true model/source hashes and process parent, then imports torch.
No CUDA touches other physical GPUs, no DeepSeek process changes.
Four source TRAIN scoring-only C1 contexts, not student training.
"""
from __future__ import annotations
import ctypes,hashlib,json,msvcrt,os,struct,subprocess,sys,time
from ctypes import wintypes
from datetime import datetime,timezone
from pathlib import Path

ROOT=Path(r"F:\Tensor64-TeacherEval\C1-LFM-Posttrained-Parity-20261101\BF16-PERF-20261101-01")
SOURCE=Path(r"F:\Tensor64-TeacherEval\C1-LFM-Posttrained-Parity-20261101\C1-native-score-inputs")
MODEL=Path(r"F:\Tensor64-TeacherModels\LFM2.5-8B-A1B-POST-BF16-5dd22602")
LEASE=Path(r"\\10.77.0.2\NVM\AI_Agent_Runtime\state\wrx80\gpu-lease.tsv")
UUID="GPU-67dee5f9-d668-a5de-60c4-44fc348051f3"
HOLDER="SCO-301-LFMPOST-BF16-GPU2-20261101-PERF01"
BF16_SHA="c9b9e3c4b3be50b576e6da8c02de1b4223614ffe131d812abf92bb84421f6217"
SRC_SHA="ce23cce2cb3ac015b9d435ccbad08d876af008466ca169880dad07e32b20dcd9"
WINPY=r"E:\z-build\venv-teacher-bakeoff\Scripts\python.exe"
RESULT=ROOT/"SCORING_OUTPUT"
ALLOWED_EXCLUSIONS={1284608,1284691,1284957}

def sha(p):
 h=hashlib.sha256()
 with Path(p).open("rb") as f:
  for b in iter(lambda:f.read(16*1024*1024),b""):h.update(b)
 return h.hexdigest()

def run(argv,timeout=28):
 p=subprocess.run(argv,text=True,capture_output=True,timeout=timeout,check=True)
 return p.stdout.strip()

def gpu_sample():
 lines=run(["nvidia-smi","-i","2","--query-gpu=uuid,memory.used,memory.free,utilization.gpu,power.limit","--format=csv,noheader,nounits"]).splitlines()
 if len(lines)!=1:raise RuntimeError("GPU2 telemetry missing")
 v=[x.strip() for x in lines[0].split(",")]
 if v[0]!=UUID or int(v[1])>256 or int(v[3])>5 or abs(float(v[4])-400)>1:
  raise RuntimeError("GPU2 UUID/idle/power policy fails")
 apps=run(["nvidia-smi","--query-compute-apps=pid,gpu_uuid,process_name","--format=csv,noheader"])
 if UUID in apps:raise RuntimeError("GPU2 has active CUDA compute")
 return {"uuid":v[0],"usedMiB":int(v[1]),"freeMiB":int(v[2]),"utilPercent":int(v[3]),"powerLimitW":float(v[4])}

def gate_events():
 ps=r"""$ErrorActionPreference='Stop';
$x="*[System[TimeCreated[timediff(@SystemTime) <= 86400000] and ((Provider[@Name='Microsoft-Windows-WHEA-Logger'] and (Level=1 or Level=2 or EventID=18 or EventID=20 or EventID=46)) or (Provider[@Name='Display'] and EventID=4101) or (Provider[@Name='nvlddmkm'] and (Level=1 or Level=2)))]]";
$e=@();try{$e=@(Get-WinEvent -LogName System -FilterXPath $x -MaxEvents 100 -ErrorAction Stop)}catch{if($_.FullyQualifiedErrorId -notlike '*NoMatchingEventsFound*'){throw}};
$r=@($e|Select-Object @{n='recordId';e={$_.RecordId}},@{n='provider';e={$_.ProviderName}},@{n='eventId';e={$_.Id}},@{n='level';e={$_.Level}});
$r|ConvertTo-Json -Compress -Depth 3"""
 raw=run(["pwsh","-NoProfile","-NonInteractive","-Command",ps])
 records=json.loads(raw) if raw else []
 if isinstance(records,dict):records=[records]
 if not isinstance(records,list):raise RuntimeError("events payload not structured")
 for x in records:
  if (x.get("recordId") not in ALLOWED_EXCLUSIONS or
      x.get("provider")!="nvlddmkm" or x.get("eventId")!=153 or x.get("level")!=2):
   raise RuntimeError("fatal/unapproved Windows hardware event in rolling 24h: "+str(x.get("recordId")))
 return records

def gate_resources():
 free_bytes=int(run(["pwsh","-NoProfile","-Command","(Get-PSDrive E).Free"]))
 if free_bytes<40*1024**3:raise RuntimeError("E reserve below 40 GiB")
 ram_mib=float(run(["pwsh","-NoProfile","-Command","(Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory"]))
 if ram_mib<48*1024**2:raise RuntimeError("DeepSeek host RAM headroom below 48GiB")
 if Path(r"E:\Tensor64\runs\PAUSE_ALL").exists():raise RuntimeError("PAUSE_ALL")
 for q in (Path(r"T:\z-scratch\t64q1\queue\pending"),Path(r"T:\z-scratch\t64q1\queue\running")):
  if not q.is_dir() or any(q.iterdir()):raise RuntimeError("WRX tensor queue busy/unavailable")
 task=run(["pwsh","-NoProfile","-Command","$x=Get-ScheduledTask -TaskName 'WRX-GLMEngine';$x.State.ToString()"])
 if task=="Running":raise RuntimeError("WRX GLM manual task currently running")
 return {"e_free_bytes":free_bytes,"ram_free_mib":ram_mib}

def lease_snapshot():
 return LEASE.read_bytes()

def cas_exact(oldrow_expected:bytes,holder_new:bytes,reason:str):
 k=ctypes.WinDLL("kernel32",use_last_error=True)
 k.CreateFileW.argtypes=[wintypes.LPCWSTR,wintypes.DWORD,wintypes.DWORD,wintypes.LPVOID,wintypes.DWORD,wintypes.DWORD,wintypes.HANDLE]
 k.CreateFileW.restype=wintypes.HANDLE
 h=k.CreateFileW(str(LEASE),0xC0000000,0,None,3,0x80,None)
 if h is None or h==ctypes.c_void_p(-1).value:raise ctypes.WinError(ctypes.get_last_error())
 fd=msvcrt.open_osfhandle(h,os.O_RDWR|os.O_BINARY)
 with os.fdopen(fd,"r+b",buffering=0) as f:
  old=f.read();lines=old.splitlines(keepends=True)
  indices=[i for i,x in enumerate(lines) if x.startswith(b"2\t")]
  if len(indices)!=1 or lines[indices[0]].rstrip(b"\r\n")!=oldrow_expected:
   raise RuntimeError("lease ownership CAS changed")
  i=indices[0]
  orig=lines[i]
  now=datetime.now(timezone.utc).isoformat()
  newrow=b"2\t"+holder_new+b"\t"+reason.encode()+b"\t"+now.encode()+b"\tSCO-301 bounded direct GPU2 BF16 source-scoring run"
  eol=b"\r\n" if orig.endswith(b"\r\n") else b"\n"
  lines[i]=newrow+eol
  new=b"".join(lines)
  f.seek(0);f.truncate(0);f.write(new);f.flush();os.fsync(f.fileno())
 after=lease_snapshot()
 if after!=new:raise RuntimeError("lease CAS readback mismatched")
 if old.replace(orig,lines[i],1)!=after:raise RuntimeError("another GPU lease row changed")
 return {"before":sha_bytes(old),"after":sha_bytes(after),"newrow":newrow.decode()}

def sha_bytes(b):return hashlib.sha256(b).hexdigest()

def all26():
 raw=(SOURCE/"requests.bin").read_bytes()
 if sha_bytes(raw)!=SRC_SHA or raw[:8]!=b"T64RQ002" or struct.unpack_from("<II",raw,8)!=(2,26):
  raise ValueError("C1 approved original native score request changed")
 cursor=16;out=bytearray(b"T64RQ002"+struct.pack("<II",2,26))
 for idx in range(26):
  start=cursor
  nname,ntokens,nrows=struct.unpack_from("<III",raw,cursor);cursor+=12+nname+4*ntokens+16*nrows
  out.extend(raw[start:cursor])
 if cursor!=len(raw) or len(out)!=len(raw):raise ValueError("full26 C1 native scorer packet length/readback mismatch before model weights load")
 return bytes(out)

def worker():
 if os.getenv("T64_GPU2_LEASE_HOLDER")!=HOLDER or os.getenv("CUDA_VISIBLE_DEVICES")!=UUID:
  raise RuntimeError("CUDA/lease identity missing")
 if int(os.environ.get("T64_PARENT_PID","0"))<=0:
  raise RuntimeError("trusted parent absent")
 ps=run(["pwsh","-NoProfile","-Command",f"(Get-CimInstance Win32_Process -Filter 'ProcessId={os.getpid()}').ParentProcessId"])
 real_parent=int(ps)
 expected_parent=int(os.environ["T64_PARENT_PID"])
 if real_parent!=expected_parent:
  # Windows venv python.exe is a verified launcher redirector: real Python
  # child is a GRANDCHILD of the supervisor, not its immediate child.
  probe=run(["pwsh","-NoProfile","-Command",
    f"(Get-CimInstance Win32_Process -Filter 'ProcessId={real_parent}') | Select-Object ParentProcessId,Name,ExecutablePath,CommandLine | ConvertTo-Json -Compress"])
  bridge=json.loads(probe)
  expected_launcher=WINPY.lower()
  expected_script=str(Path(__file__).resolve()).lower()
  if (int(bridge.get("ParentProcessId",0))!=expected_parent or
      str(bridge.get("Name","")).lower()!="python.exe" or
      str(bridge.get("ExecutablePath","")).lower()!=expected_launcher or
      expected_script not in str(bridge.get("CommandLine","")).lower() or
      "--worker" not in str(bridge.get("CommandLine","")).lower()):
   raise RuntimeError("worker was not launched by exact approved venv redirector under original supervisor")
 if HOLDER not in lease_snapshot().decode():raise RuntimeError("actual canonical GPU2 lease no longer owned by this scorer")
 if sha(MODEL/"model.safetensors")!=BF16_SHA or sha(SOURCE/"requests.bin")!=SRC_SHA:
  raise RuntimeError("source model or C1 changed before BF16 load")
 # Model is imported only after resource/lease checks.
 import torch
 import numpy as np
 from transformers import AutoModelForCausalLM
 torch.set_num_threads(2)
 if not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise RuntimeError("physical GPU2 CUDA isolate is not exactly one visible device")
 cap=torch.cuda.get_device_properties(0)
 if cap.total_memory<23*1024**3:raise RuntimeError("RTX3090 VRAM capacity unexpectedly low")
 out=ROOT/"SCORING_OUTPUT"
 out.mkdir(exist_ok=False)
 req=all26()
 (out/"C1_ALL26_REQUESTS.bin").write_bytes(req)
 # Immutable original teacher GPT logits with bf16 ref. The model is very
 # large; low_cpu_mem_usage avoids a second full CPU weights clone.
 t0=time.monotonic()
 model=AutoModelForCausalLM.from_pretrained(str(MODEL),dtype=torch.bfloat16,
        device_map={"":"cuda:0"},low_cpu_mem_usage=True,local_files_only=True,
        attn_implementation="sdpa").eval()
 model_loaded_seconds=time.monotonic()-t0
 if torch.cuda.memory_allocated()>=23*1024**3:raise RuntimeError("BF16 leaves no safe VRAM for attention/logits")
 # Read exact serialized T64RQ002 row records.
 cursor=16;requested=[];full=[]
 for i in range(26):
  nname,ntokens,nrows=struct.unpack_from("<III",req,cursor);cursor+=12
  name=req[cursor:cursor+nname].decode("ascii");cursor+=nname
  tokens=struct.unpack_from("<"+"i"*ntokens,req,cursor);cursor+=4*ntokens
  rows=[struct.unpack_from("<IIiI",req,cursor+16*j) for j in range(nrows)]
  cursor+=16*nrows
  requested.append((name,tokens,rows))
 n=sum(len(rows) for _,_,rows in requested)

 import io,psutil,numpy as np
 psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
 torch.cuda.synchronize()
 import statistics
 # No disk output/prose leakage, just SHA and compact timing/rounding signals.
 # Both modes calculate full native log-softmax BEFORE any byte-projection.
 prior=Path(r"F:\Tensor64-TeacherEval\C1-LFM-Posttrained-Parity-20261101\BF16-GPU2-20261101-04\SCORING_OUTPUT\BF16_FULL_NATIVE_128K_LOGP.bin")
 if sha(prior)!="0fcbd78a8ac1757e94161fae8ba4bf5f662cefac8bec797b0931a0745bdf44aa":
  raise RuntimeError("pinned original BF16 reference changed")
 reference=np.memmap(prior,dtype="<f4",mode="r",offset=20,shape=(660,128000))
 counts=[len(rows) for _,_,rows in requested]
 if sum(counts)!=660:raise RuntimeError("source C1 660 rows changed")
 #
 # Candidate A is the original 660 independent GPU-softmax+CPU-readback calls.
 # Candidate B does ONE contiguous GPU gather+softmax and ONE D2H copy per
 # context: 26 total transfers instead of 660. Both use same full 128K logits.
 #
 def measure(mode,measure_output=False):
  timing=[];readback=[];position=0
  h=hashlib.sha256()
  maxdiff=0
  maxtot=0
  bytes_transferred=0
  torch.cuda.synchronize()
  start=time.perf_counter()
  with torch.inference_mode():
   for name,tokens,rows in requested:
    start_c=time.perf_counter()
    ids=torch.tensor([tokens],dtype=torch.long,device="cuda:0")
    output=model(input_ids=ids,use_cache=False,return_dict=True)
    scores=output.logits[0]
    if scores.shape!=(len(tokens),128000):raise RuntimeError("wrong source logits shape")
    if mode=="scalar":
     cpus=[]
     for pos,st,gold,sid in rows:
      scored=torch.log_softmax(scores[pos].float(),dim=-1)
      _nll=float(-scored[gold].item())
      cpus.append(scored.cpu().numpy().astype("<f4",copy=False))
     chunk=np.stack(cpus,axis=0)
    elif mode=="vector":
     positions=torch.tensor([row[0] for row in rows],device="cuda:0",dtype=torch.long)
     chunk=torch.log_softmax(scores.index_select(0,positions).float(),dim=-1).cpu().numpy().astype("<f4",copy=False)
    else:raise ValueError("unknown path")
    torch.cuda.synchronize()
    end_c=time.perf_counter()
    timing.append(end_c-start_c)
    bytes_transferred+=chunk.nbytes
    if chunk.shape!=(len(rows),128000):raise RuntimeError("scored row shape changed")
    if measure_output:
     cmp=np.abs(chunk.astype(np.float64)-reference[position:position+len(rows)].astype(np.float64))
     maxdiff=max(maxdiff,float(cmp.max()))
     maxtot=max(maxtot,float(np.max(np.abs(np.exp(chunk.astype(np.float64)).sum(axis=-1)-1.0))))
     h.update(chunk.tobytes())
    position+=len(rows)
    del ids,output,scores,chunk
  torch.cuda.synchronize()
  elapsed=time.perf_counter()-start
  if position!=660:raise RuntimeError("C1 source scoped row-count mismatch")
  if measure_output and (maxdiff>1e-4 or maxtot>5e-5):
   raise RuntimeError("proposed native full logits differ from original BF16 oracle")
  return {"mode":mode,"elapsed_seconds":elapsed,"rows":position,
          "input_native_tokens":sum(len(tokens) for _,tokens,_ in requested),
          "source_valid_full_logits_rows_per_second":position/elapsed,
          "input_token_throughput_per_second":sum(len(tokens) for _,tokens,_ in requested)/elapsed,
          "per_context_seconds":timing,
          "D2H_bytes":bytes_transferred,"full_native_sha256":h.hexdigest() if measure_output else None,
          "max_abs_logp_diff_to_original":maxdiff if measure_output else None,
          "max_source_mass_error":maxtot if measure_output else None}
 # Warm up each mode on the exact source, then three trials per mode,
 # alternating order to reduce clock drift.
 warm1=measure("scalar")
 warm2=measure("vector")
 measured=[]
 for mode in ["vector","scalar","scalar","vector","vector","scalar"]:
  measured.append(measure(mode,measure_output=True))
 bymode={}
 for mode in ["scalar","vector"]:
  rows=[r for r in measured if r["mode"]==mode]
  bymode[mode]={
    "wall_seconds": [r["elapsed_seconds"] for r in rows],
    "median_wall_seconds":statistics.median(r["elapsed_seconds"] for r in rows),
    "median_scored_rows_per_sec":statistics.median(r["source_valid_full_logits_rows_per_second"] for r in rows),
    "max_abs_native_full_logp_deviation":max(r["max_abs_logp_diff_to_original"] for r in rows),
    "max_full_native_mass_error":max(r["max_source_mass_error"] for r in rows),
    "unique_output_sha256":sorted(set(r["full_native_sha256"] for r in rows)),
    "GPU_D2H_bytes":rows[0]["D2H_bytes"],
  }
 speed=bymode["scalar"]["median_wall_seconds"]/bymode["vector"]["median_wall_seconds"]
 receipt={
  "schema":"tensor64-official-posttrained-LFM-BF16-GPU2-profile-vectorization-v1",
  "source_C1_requests_sha256":SRC_SHA,
  "model_BF16_sha256":BF16_SHA,
  "device_uuid":UUID,
  "CPU_threads":2,
  "worker_priority":"below_normal",
  "C1_source_contexts":26,
  "C1_scored_native_rows":660,
  "original_full_native_oracle_sha256":"0fcbd78a8ac1757e94161fae8ba4bf5f662cefac8bec797b0931a0745bdf44aa",
  "baseline_individual_CPU_transfer_calls_per_pass":660,
  "optimized_vector_CPU_transfer_calls_per_pass":26,
  "native_full_vocab_width":128000,
  "source_student_training_approved":False,
  "measured":bymode,
  "vectorized_vs_original_median_speedup":speed,
  "model_load_seconds":model_loaded_seconds,
  "gpu_peak_allocated_bytes":torch.cuda.max_memory_allocated(),
  "comparison_pins_CPU_GPU_unchanged":True,
  "experimental_correctness_tolerance_nats":1e-4,
 }
 report=out/"PROFILE_RECEIPT.json"
 with report.open("x") as f:json.dump(receipt,f,indent=2,sort_keys=True)
 if json.loads(report.read_text())!=receipt:raise IOError("profile receipt mismatch")
 print("BF16_GPU2_VECTOR_PROFILE",json.dumps({"baseline_median_s":bymode["scalar"]["median_wall_seconds"],
   "optimized_median_s":bymode["vector"]["median_wall_seconds"],
   "speedup":speed,
   "baseline_rows_s":bymode["scalar"]["median_scored_rows_per_sec"],
   "optimized_rows_s":bymode["vector"]["median_scored_rows_per_sec"],
   "max_abs_delta":bymode["vector"]["max_abs_native_full_logp_deviation"],
   "source_rows":660,
   "receipt_sha256":sha(report)}),flush=True)

def supervisor():
 if RESULT.exists():raise FileExistsError("create-only BF16 scorer result")
 if sha(MODEL/"model.safetensors")!=BF16_SHA or sha(SOURCE/"requests.bin")!=SRC_SHA:
  raise RuntimeError("official source weight/content changed")
 gpu=gpu_sample()
 ev=gate_events()
 resource=gate_resources()
 old=lease_snapshot()
 oldrow=next((x for x in old.splitlines() if x.startswith(b"2\t")),b"")
 if oldrow.split(b"\t")[1]!=b"free":raise RuntimeError("GPU2 not canonically free")
 lease=cas_exact(oldrow,HOLDER.encode(),"source-scoped LFM BF16 reference scoring")
 ROOT.joinpath("SUPERVISOR_START.json").write_text(json.dumps(
  {"holder":HOLDER,"gpu":gpu,"exclusions":ev,"resources":resource,"lease":lease},indent=2))
 env=os.environ.copy()
 env["CUDA_VISIBLE_DEVICES"]=UUID
 env["CUDA_DEVICE_ORDER"]="PCI_BUS_ID"
 env["T64_GPU2_LEASE_HOLDER"]=HOLDER
 env["T64_PARENT_PID"]=str(os.getpid())
 env["OMP_NUM_THREADS"]="2"
 env["OPENBLAS_NUM_THREADS"]="2"
 env["HF_HUB_OFFLINE"]="1"
 env["HF_HUB_DISABLE_TELEMETRY"]="1"
 env["PYTORCH_CUDA_ALLOC_CONF"]="expandable_segments:True"
 exe=[WINPY,str(Path(__file__).resolve()),"--worker"]
 start=time.monotonic()
 try:
  with (ROOT/"WORKER_STDOUT.log").open("xb") as out,(ROOT/"WORKER_STDERR.log").open("xb") as err:
   p=subprocess.Popen(exe,env=env,stdout=out,stderr=err,cwd=ROOT)
   try:rc=p.wait(timeout=360)
   except subprocess.TimeoutExpired:
    p.terminate()
    try:rc=p.wait(timeout=12)
    except subprocess.TimeoutExpired:
     p.kill();rc=p.wait(timeout=20)
  # The worker is *gone* before lease release and CUDA memory is tested.
  sample=gpu_sample()
 finally:
  # On a failed child with CUDA still resident, retain lease for human review.
  if gpu_sample()["usedMiB"]==0:
   after=next(x for x in lease_snapshot().splitlines() if x.startswith(b"2\t"))
   release=cas_exact(after,b"free","SCO-301 BF16 GPU2 scorer completed; no CUDA process resident")
   ROOT.joinpath("SUPERVISOR_END.json").write_text(json.dumps({"run_exit":locals().get("rc"),
     "elapsed_seconds":time.monotonic()-start,"released":release},indent=2))
  else:
   raise RuntimeError("GPU2 retains CUDA memory, lease not safe to release")
 if rc:raise RuntimeError("BF16 worker failed: "+str(rc))
 print("GPU2_BF16_RUN_COMPLETE_AND_RELEASED",flush=True)

if __name__=="__main__":
 if len(sys.argv)==2 and sys.argv[1]=="--worker":worker()
 elif len(sys.argv)==1:supervisor()
 else:raise SystemExit("usage: script [--worker]")
