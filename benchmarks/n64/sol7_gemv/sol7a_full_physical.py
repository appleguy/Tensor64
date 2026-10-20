#!/usr/bin/env python3
"""One-attempt SOL7-A signed48 physical numerical acceptance.

Uses ONLY scripts.sc64_lock.sc64_session, never retries a crashed or hung
console, and performs no AUX or SRAM reads during guest execution.
Private raw evidence: /Volumes/NVM/Tensor64-Private/working/sol7_gemv/.
No SC64 upload happens if the main-only guard, artifact identity, or
exclusive session preflight fails.
"""
from __future__ import annotations
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import select
import shutil
import sys
import time
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"scripts"))
import sc64_live as live
from sc64_lock import sc64_session

WORK=Path("/Volumes/NVM/AI Agent Runtime/tmp/sol7/full_guest")
PRIVATE=Path("/Volumes/NVM/Tensor64-Private/working/sol7_gemv")
EXPECTED={
    (32,64):4,(512,512):4,(128,512):4,(1024,512):4,
    (512,1024):6,(8192,128):4,
}
FULL_TERMINAL="T64BENCH,SOL7A_FULL_PASS,runs=26,shapes=6,mode=4,overflow_cancellation=1,final_overflow_reject=1"
CANARY_TERMINAL="T64BENCH,SOL7A_GUEST_PASS,cases=88,raw_exact=1,q6_exact=1"
FULL_ROM_SHA="1c2981c871b09b3ad360659655030e8aa3e9224495e598e2e500fda74ee8688b"
CANARY_ROM_SHA="23912b258c80d82feb75e403e230e562500f38c07aeb722a8828b460b7a5b42c"


def strict_log(text,kind="full"):
    if kind=="canary":
        if CANARY_TERMINAL not in text:return False,"No canary terminal marker"
        if any(x in text for x in ("T64BENCH,CRASH,","SOL7A FAIL",
                       "T64BENCH,SOL7A_GUEST_FAIL","RSP CRASH","ASSERTION FAILED")):
            return False,"Canary failure/crash"
        scales={1,2,3,255,256,511,512,513,16383,16384,32767}
        cases=re.findall(r"T64BENCH,SOL7A_COMMAND_DONE,mode=(\d+),scale=(\d+)",text)
        expected={(mode,scale) for mode in range(8) for scale in scales}
        got={(int(mode),int(scale)) for mode,scale in cases}
        if len(cases)!=88 or got!=expected:return False,"Missing or duplicated canary cases"
        return True,"88 unique RSP lanes/VSAR/VCO canary commands passed"
    if FULL_TERMINAL not in text:return False,"No exact terminal marker"
    if any(x in text for x in ("T64BENCH,CRASH,","T64BENCH,SOL7A_FULL_FAIL",
                                "T64BENCH,SOL7A_FULL_FATAL","RSP CRASH","ASSERTION FAILED")):
        return False,"Guest failure/crash"
    pairs=re.findall(r"T64BENCH,SOL7A_FULL_SHAPE_PASS,rows=(\d+),cols=(\d+),mode=(\d+),results=(\d+)",text)
    if len(pairs)!=26:return False,f"Expected 26 shape lines, got {len(pairs)}"
    observed={}
    for r,c,m,count in pairs:
        k=(int(r),int(c));idx=int(m)
        if k not in EXPECTED or int(count)!=int(r):return False,f"Unexpected shape/row {r}/{c}/{count}"
        if idx in observed.setdefault(k,set()):return False,f"Duplicate {(k,idx)}"
        observed[k].add(idx)
    if any(observed.get(k)!=set(range(v)) for k,v in EXPECTED.items()):
        return False,f"Missing modes: {observed}"
    return True,"26 unique guest executions; final-overflow rejected; cancellation accepted"

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--kind",choices=("canary","full"),default="canary")
    ap.add_argument("--wait-lock",type=float,default=0.0,
                    help="Seconds to queue behind other agents; 0 refuses if busy")
    ap.add_argument("--timeout",type=float,default=300)
    ns=ap.parse_args()
    if ns.wait_lock<0 or ns.timeout<=0 or ns.timeout>600:
        raise SystemExit("Invalid bounded lock/run timeout")
    live.guard()
    is_canary=ns.kind=="canary"
    rom=(Path("/Volumes/NVM/AI Agent Runtime/tmp/sol7/guest") if is_canary else WORK)/("sol7a_guest.z64" if is_canary else "sol7a_full_guest.z64")
    elf=(Path("/Volumes/NVM/AI Agent Runtime/tmp/sol7/guest") if is_canary else WORK)/("sol7a_guest.elf" if is_canary else "sol7a_full_guest.elf")
    if not rom.is_file() or not elf.is_file():raise SystemExit("Guest build missing")
    source_sha=hashlib.sha256((ROOT/("benchmarks/n64/sol7_gemv/rsp_sol7a_affine_raw_tile.S" if is_canary else "benchmarks/n64/sol7_gemv/rsp_sol7a_full_matrix.S")).read_bytes()).hexdigest()
    digest=hashlib.sha256(rom.read_bytes()).hexdigest()
    if digest!=(CANARY_ROM_SHA if is_canary else FULL_ROM_SHA):
        raise SystemExit("ROM digest mismatch; independently requalify Ares first")
    expected_source="unsupported"
    print("PRECHECK ROM_SHA",digest,"RSP_SOURCE_SHA",source_sha,flush=True)
    started=dt.datetime.now(dt.timezone.utc)
    out=PRIVATE/("physical-"+ns.kind+"-"+started.strftime("%Y%m%dT%H%M%SZ"))
    with sc64_session("SOL7-A "+ns.kind+" strict numerical acceptance (one-attempt)",
                      wait_timeout=ns.wait_lock,hold_timeout=840,
                      preflight_ping=True,teardown_reboot=True) as session:
        # The session.port is a serial device path, whereas deployer requires
        # ftdi:// or serial:// URI. The old upload failed on this distinction
        # without sending a guest ROM; resolve backend under this lock.
        deploy_port=live.choose_port()
        out.mkdir(parents=True,exist_ok=False)
        receipt={"status":"LOCKED","started_utc":started.isoformat(),"rom_sha256":digest,
                 "source_sha256":source_sha,"source_commit":os.popen(
                    "git -C '"+str(ROOT)+"' rev-parse HEAD").read().strip(),
                 "lock_name":"sc64_session", "port":deploy_port, "serial_device":session.port,
                 "physical_upload_performed":False,
                 "physical_measurement_taken":False,
                 "no_aux_or_sram_poll_during_guest":True,"attempts":1}
        def save():
            (out/"receipt.json").write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n")
        save()
        shutil.copyfile(rom,out/rom.name)
        shutil.copyfile(elf,out/elf.name)
        proc=None
        try:
            cp=live.deployer_cmd(deploy_port,
                ["upload","--reboot","--save-type","sram","--no-shadow",str(rom)],
                timeout=120)
            (out/"upload.log").write_text(cp.stdout+cp.stderr)
            receipt["upload_returncode"]=cp.returncode
            receipt["physical_upload_performed"]=cp.returncode==0
            save()
            if cp.returncode:raise RuntimeError("Upload failed; no retry")
            proc=live.debug_process(deploy_port)
            collected=""
            deadline=time.monotonic()+ns.timeout
            with (out/"guest_usb.log").open("w") as f:
                while time.monotonic()<deadline:
                    ready,_,_=select.select([proc.stdout.fileno()],[],[],
                        max(0,min(0.25,deadline-time.monotonic())))
                    if not ready:
                        if proc.poll() is not None:raise RuntimeError("Listener exited")
                        continue
                    block=os.read(proc.stdout.fileno(),65536)
                    if not block:raise RuntimeError("Listener EOF")
                    txt=block.decode("utf-8",errors="replace")
                    collected+=txt;f.write(txt);f.flush()
                    if any(x in collected for x in ("T64BENCH,CRASH,",
                        "T64BENCH,SOL7A_FULL_FATAL","T64BENCH,SOL7A_FULL_FAIL",
                         "T64BENCH,SOL7A_GUEST_FAIL","SOL7A FAIL","RSP CRASH")):
                        raise RuntimeError("Guest failure/crash; STOP no retry")
                    if (CANARY_TERMINAL if is_canary else FULL_TERMINAL) in collected:break
                else:raise TimeoutError("Guest terminal missing; STOP no retry")
            ok,reason=strict_log(collected,ns.kind)
            receipt["validation"]=reason
            receipt["physical_measurement_taken"]=ok
            receipt["status"]="MEASURED-PHYS PASS" if ok else "FAILED"
            save()
            print("SOL7_PHYSICAL_RESULT",receipt["status"],reason,"CAPTURE",out,flush=True)
            if not ok:raise RuntimeError(reason)
        except BaseException as e:
            receipt["status"]="FAILED"
            receipt["error"]=f"{type(e).__name__}: {e}"
            save()
            print("SOL7_PHYSICAL_FAILURE",receipt["error"],"CAPTURE",out,flush=True)
            raise
        finally:
            live.terminate_child(proc)
            receipt["ended_utc"]=dt.datetime.now(dt.timezone.utc).isoformat()
            save()
    print("SC64_SESSION_RELEASED",flush=True)

if __name__=="__main__":main()
