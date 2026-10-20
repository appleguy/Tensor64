#!/usr/bin/env python3
"""Run only the SOL7-A locally built guest under Ares; NO physical SC64 access.
Owns and terminates only the process it starts. Preserves log in NVM scratch.
Strict PASS requires actual guest output; timeouts are NOT PASS.
"""
from pathlib import Path
import hashlib, shutil, subprocess, time, sys, os
ROOT = Path(__file__).resolve().parents[3]
SCRATCH = Path("/Volumes/NVM/AI Agent Runtime/tmp/sol7")
ROM = SCRATCH / "guest/sol7a_guest.z64"
ARES = Path("/Applications/ares.app/Contents/MacOS/ares")
OUT = SCRATCH / "ares_guest"
subprocess.run([str(ROOT/"scripts/check_upstream_main_only.sh")],cwd=ROOT,check=True)
if not ROM.is_file() or not ARES.is_file():
    raise SystemExit("Missing built ROM or Ares")
OUT.mkdir(parents=True,exist_ok=True)
# Keep exact ROM bytes: do not patch the save-type header or IDs.
dst=OUT/"sol7a_guest.z64"
shutil.copy2(ROM,dst)
log=OUT/"sol7a_guest.log"
print("ARES ROM SHA256", hashlib.sha256(dst.read_bytes()).hexdigest(),flush=True)
with open(log,"wb") as f:
    proc=subprocess.Popen([str(ARES),"--system","Nintendo 64","--no-file-prompt",
      "--setting","Audio/Driver=None",
      "--setting","Video/Driver=Metal",
      "--setting","Video/Blocking=false",
      "--setting","Input/Defocus=Block",
      "--setting","Nintendo64/ExpansionPak=true",str(dst)],
      cwd=OUT,stdout=f,stderr=subprocess.STDOUT)
    result="TIMEOUT"
    try:
        start=time.monotonic()
        while time.monotonic()-start<45:
            time.sleep(1)
            text=log.read_text(errors="replace")
            if "T64BENCH,CRASH,kind=rsp" in text or "RSP CRASH" in text:
                result="GUEST_RSP_CRASH";break
            if "T64BENCH,CRASH,kind=rsp" in text or "RSP CRASH" in text:
                result="RSP_CRASH";break
            if "T64BENCH,SOL7A_GUEST_FAIL" in text or "SOL7A FAIL raw" in text or "SOL7A FAIL Q6" in text:
                result="GUEST_FAIL";break
            if "T64BENCH,SOL7A_GUEST_PASS,cases=88,raw_exact=1,q6_exact=1" in text:
                result="GUEST_PASS";break
            if proc.poll() is not None:
                result="EXIT_BEFORE_PASS";break
    finally:
        if proc.poll() is None:
            proc.terminate()
            try: proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill();proc.wait(timeout=5)
text=log.read_text(errors="replace")
print("ARES_RESULT",result, "log",log, "bytes",len(text),flush=True)
print("LAST_LOG_LINES", "\n".join(text.splitlines()[-20:]),flush=True)
sys.exit(0 if result=="GUEST_PASS" else 1)
