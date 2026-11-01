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

ROOT=Path(r"F:\Tensor64-TeacherEval\C1-LFM-Posttrained-Parity-20261101\BF16-GPU2-C1-GENERATION-256-002")
SOURCE=Path(r"F:\Tensor64-TeacherEval\C1-LFM-Posttrained-Parity-20261101\C1-native-score-inputs")
MODEL=Path(r"F:\Tensor64-TeacherModels\LFM2.5-8B-A1B-POST-BF16-5dd22602")
LEASE=Path(r"\\10.77.0.2\NVM\AI_Agent_Runtime\state\wrx80\gpu-lease.tsv")
UUID="GPU-67dee5f9-d668-a5de-60c4-44fc348051f3"
HOLDER="SCO-301-LFMPOST-BF16-GPU2-20261101-C1-GENERATION256"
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

 # Source-approved student-visible contexts, no reviewer passage or facts
 # inserted. Recover exact native assistant prefix by pinned prefix-ID SHA.
 import hashlib as _hash
 from transformers import AutoTokenizer
 source_records=[json.loads(s) for s in (SOURCE/"row_index.jsonl").read_text().splitlines() if s.strip()]
 if len(source_records)!=26:raise ValueError("C1 original source-count changed")
 raw=(SOURCE/"requests.bin").read_bytes()
 if raw[:8]!=b"T64RQ002" or struct.unpack_from("<II",raw,8)!=(2,26):
  raise ValueError("original C1 binary ABI drift")
 cursor=16
 requests=[]
 for idx in range(26):
  nname,ntokens,nrows=struct.unpack_from("<III",raw,cursor);cursor+=12
  name=raw[cursor:cursor+nname].decode("ascii");cursor+=nname
  ids=struct.unpack_from("<"+"i"*ntokens,raw,cursor);cursor+=4*ntokens+16*nrows
  meta=source_records[idx]
  if name!=meta["sample_id"] or not meta["accepted_for_scoring"] or meta["accepted_for_student_training"]:
   raise ValueError("original source qualification or identity changed")
  target_hash=meta["teacher_template_prefix_id_sha256"]
  candidates=[n for n in range(1,len(ids)) if _hash.sha256(struct.pack("<"+"I"*n,*ids[:n])).hexdigest()==target_hash]
  if len(candidates)!=1:raise ValueError("native assistant prefix fingerprint not uniquely verified")
  requests.append((name,meta["source_family"],meta["record_lineage_sha256"],meta["assistant_content_sha256"],ids[:candidates[0]]))
 if cursor!=len(raw):raise ValueError("C1 native prompt bytes trailing")
 selected=[];used_families=set()
 for item in requests:
  if item[1] not in used_families:
   selected.append(item);used_families.add(item[1])
 for item in requests:
  if len(selected)>=8:break
  if item not in selected:selected.append(item)
 if not len(selected)==8:raise ValueError("need eight scoped native answer prompts")
 t=AutoTokenizer.from_pretrained(str(MODEL),local_files_only=True)
 if t.eos_token_id!=124900 or sha(MODEL/"tokenizer.json")!="695be7802a0e4b8a81048f0ff5ebb7fc811a0ba5a6be63dbb24deb5a81096f41":
  raise ValueError("post-trained LFM chat termination/identity not verified")
 answers=[]
 with torch.inference_mode():
  for name,family,lineage,approved_answer_sha,prefix in selected:
   native_prefix=torch.tensor([prefix],dtype=torch.long,device="cuda:0")
   generated=model.generate(input_ids=native_prefix,max_new_tokens=256,
      do_sample=False,eos_token_id=124900,pad_token_id=124900,
      use_cache=True)
   emitted=generated[0,len(prefix):].cpu().tolist()
   full=t.decode(emitted,skip_special_tokens=False,clean_up_tokenization_spaces=False)
   answer={
      "source_sample_id":name,
      "source_family":family,
      "source_lineage_sha256":lineage,
      "approved_ultra_answer_sha256":approved_answer_sha,
      "native_generation_prefix_sha256":_hash.sha256(struct.pack("<"+"I"*len(prefix),*prefix)).hexdigest(),
      "source_prefix_length":len(prefix),
      "raw_generated_token_ids":emitted,
      "raw_generated_text":full,
      "raw_generated_sha256":_hash.sha256(full.encode("utf8")).hexdigest(),
      "emitted_token_count":len(emitted),
      "native_chat_eot_reached":124900 in emitted,
      "max_new_tokens":256,
      "uses_original_reasoning_policy":True,
      "is_independently_reviewed_factual_answer":False,
      "usable_as_student_training_target":False,
   }
   answers.append(answer)
   torch.cuda.synchronize()
 private=out/"BEHAVIOR_SCORED_ANSWERS_PRIVATE.jsonl"
 with private.open("x",encoding="utf8") as writer:
  for row in answers:writer.write(json.dumps(row,ensure_ascii=False)+"\n")
 receipt={
   "schema":"tensor64-official-posttrained-LFM-BF16-C1-answer-behavior-probe-v1",
   "model_source_sha256":BF16_SHA,
   "source_C1_SHA256":SRC_SHA,
   "source_scoped_train_records_only":True,
   "source_passage_in_teacher_context":False,
   "native_chat_eot_id":124900,
   "max_generation_tokens_per_prompt":256,
   "samples":len(answers),
   "source_families":len(set(a["source_family"] for a in answers)),
   "terminated_by_native_EOT":sum(a["native_chat_eot_reached"] for a in answers),
   "average_emitted_tokens":sum(a["emitted_token_count"] for a in answers)/len(answers),
   "model_load_seconds":model_loaded_seconds,
   "gpu_peak_allocated_bytes":torch.cuda.max_memory_allocated(),
   "private_output_sha256":sha(private),
   "not_a_factual_quality_score":True,
   "not_approved_for_student_training":True,
   "no_additional_GPU_processes":True,
   "output_file":str(private)
 }
 manifest=out/"BEHAVIOR_MANIFEST.json"
 with manifest.open("x") as f:json.dump(receipt,f,indent=2)
 if json.loads(manifest.read_text())!=receipt:raise IOError("generation manifest readback differs")
 print(json.dumps({"samples":len(answers),"families":receipt["source_families"],
     "terminated_EOT":receipt["terminated_by_native_EOT"],
     "average_tokens":receipt["average_emitted_tokens"],
     "receipt_sha256":sha(manifest)}),flush=True)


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
