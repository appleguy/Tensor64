#!/usr/bin/env python3
"""Fail-closed Ares full GEMV acceptance, never touches physical console."""
from pathlib import Path
import hashlib, subprocess, shutil, time, sys
base=Path("/Volumes/NVM/AI Agent Runtime/tmp/sol7")
rom=base/"full_guest/sol7a_full_guest.z64"
ares=Path("/Applications/ares.app/Contents/MacOS/ares")
out=base/"ares_full"
if not rom.exists() or not ares.exists():
    raise SystemExit("Missing full guest ROM/Ares")
out.mkdir(parents=True,exist_ok=True)
dest=out/"sol7a_full_guest.z64"
shutil.copy2(rom,dest)
log=out/"sol7a_full_guest.log"
print("ARES_FULL_SHA256",hashlib.sha256(dest.read_bytes()).hexdigest(),flush=True)
args=[str(ares),"--system","Nintendo 64","--no-file-prompt",
      "--setting","Audio/Driver=None","--setting","Video/Driver=Metal",
      "--setting","Video/Blocking=false","--setting","Input/Defocus=Block",
      "--setting","Nintendo64/ExpansionPak=true",str(dest)]
result="TIMEOUT"
with log.open("wb") as f:
    proc=subprocess.Popen(args,cwd=out,stdout=f,stderr=subprocess.STDOUT)
    try:
        for _ in range(120):
            time.sleep(1)
            txt=log.read_text(errors="replace")
            if "T64BENCH,SOL7A_FULL_FAIL" in txt or "T64BENCH,SOL7A_FULL_FATAL" in txt:
                result="GUEST_FAIL";break
            if "RSP CRASH" in txt or "T64BENCH,CRASH" in txt:
                result="RSP_CRASH";break
            if "T64BENCH,SOL7A_FULL_PASS,runs=26,shapes=6,mode=4,overflow_cancellation=1,final_overflow_reject=1" in txt:
                result="GUEST_PASS";break
            if proc.poll() is not None:
                result="EXIT_BEFORE_PASS";break
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill();proc.wait(timeout=5)
txt=log.read_text(errors="replace")
print("ARES_FULL_RESULT",result,"SHAPE_PASS_LINES",txt.count("SOL7A_FULL_SHAPE_PASS"),
      "log",log,"bytes",len(txt),flush=True)
print("LAST_LOG_LINES","\n".join(txt.splitlines()[-30:]),flush=True)
sys.exit(0 if result=="GUEST_PASS" and txt.count("SOL7A_FULL_SHAPE_PASS")==26 else 1)
