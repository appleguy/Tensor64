#!/usr/bin/env python3
"""Host-only Ares smoke for SOL7-A shape v7-compatible timing harness.
Ares tick-derived MMACs are NEVER physical throughput measurements.
"""
from pathlib import Path
import hashlib,subprocess,shutil,time,sys,re
R=Path("/Volumes/NVM/AI Agent Runtime/tmp/sol7")
rom=R/"timing_guest/sol7a_timing_guest.z64"
ares=Path("/Applications/ares.app/Contents/MacOS/ares")
out=R/"ares_timing"
if not rom.exists() or not ares.exists():raise SystemExit("Missing Ares/ROM")
out.mkdir(parents=True,exist_ok=True)
dst=out/"sol7a_timing_guest.z64";shutil.copy2(rom,dst)
log=out/"sol7a_timing_guest.log"
sha=hashlib.sha256(dst.read_bytes()).hexdigest()
print("ARES_TIMING_SHA256",sha,flush=True)
args=[str(ares),"--system","Nintendo 64","--no-file-prompt",
      "--setting","Audio/Driver=None","--setting","Video/Driver=Metal",
      "--setting","Video/Blocking=false","--setting","Input/Defocus=Block",
      "--setting","Nintendo64/ExpansionPak=true",str(dst)]
result="TIMEOUT"
with log.open("wb") as f:
    proc=subprocess.Popen(args,cwd=out,stdout=f,stderr=subprocess.STDOUT)
    try:
        for _ in range(150):
            time.sleep(1)
            t=log.read_text(errors="replace")
            if "T64SOL7,FAIL" in t or "T64BENCH,CRASH," in t or "RSP CRASH" in t:
                result="FAIL";break
            if "T64SOL7,DONE,pass=1,shapes=5" in t:
                result="PASS";break
            if proc.poll() is not None:result="EARLY_EXIT";break
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:proc.wait(timeout=5)
            except subprocess.TimeoutExpired:proc.kill();proc.wait(timeout=5)
t=log.read_text(errors="replace")
pairs=re.findall(r"T64SOL7,SHAPE,rows=(\d+),cols=(\d+),reps=(\d+),call_ticks_med=(\d+),rsp_ticks_med=(\d+),mmac_call=([0-9.]+),mmac_rsp=([0-9.]+),crc32=([0-9a-f]+),bitexact=1",t)
expected={(512,512),(128,512),(1024,512),(512,1024),(8192,128)}
ok=result=="PASS" and len(pairs)==5 and {(int(a),int(b)) for a,b,*_ in pairs}==expected
print("ARES_TIMING_RESULT",result,"SHAPES",len(pairs),"QUALIFIED",ok,flush=True)
print("SHAPE_ROWS_ARES_NOT_PHYSICAL",pairs,flush=True)
print("LOG",log,flush=True)
sys.exit(0 if ok else 1)
