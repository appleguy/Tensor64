#!/usr/bin/env python3
"""One SOL7 timing session: exact ROM, five shapes, both clock windows.
All SC64 access is enclosed in sc64_session. No retry on any failure.
"""
from __future__ import annotations
from pathlib import Path
import datetime as dt
import hashlib,json,os,re,select,shutil,sys,time
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"scripts"))
import sc64_live as live
from sc64_lock import sc64_session
from sol7a_global_gap import require_global_gap
ROM=Path("/Volumes/NVM/AI Agent Runtime/tmp/sol7/timing_guest/sol7a_timing_guest.z64")
ELF=ROM.with_suffix(".elf")
SHA="bc2814f89658c662f3ee31dfaa6d1a81eacd983375bdd87172980db1bc5f4f8b"
PRIVATE=Path("/Volumes/NVM/Tensor64-Private/working/sol7_gemv")
SHAPES={(512,512),(128,512),(1024,512),(512,1024),(8192,128)}
END="T64SOL7,DONE,pass=1,shapes=5"
ROW=re.compile(r"T64SOL7,SHAPE,rows=(\d+),cols=(\d+),reps=(\d+),call_ticks_med=(\d+),rsp_ticks_med=(\d+),mmac_call=([0-9.]+),mmac_rsp=([0-9.]+),crc32=([0-9a-f]+),bitexact=1,metadata_in_call=1,repack_offline=1")

def parse(text:str):
    if END not in text or "T64SOL7,FAIL" in text or "T64BENCH,CRASH" in text or "RSP CRASH" in text:
        raise ValueError("No successful terminal marker or guest failed")
    found={}
    rows=ROW.findall(text)
    if len(rows)!=5:raise ValueError(f"Five shape lines required, got {len(rows)}")
    for r,c,n,t,rt,mmac,rmmac,crc in rows:
        key=(int(r),int(c))
        if key not in SHAPES or key in found:raise ValueError("Unexpected or duplicate shape")
        if int(n)<5 or int(t)<=0 or int(rt)<=0 or float(mmac)<=0 or float(rmmac)<=0:
            raise ValueError("Invalid timing counters")
        found[key]={"rows":key[0],"cols":key[1],"reps":int(n),
                    "call_ticks_med":int(t),"rsp_ticks_med":int(rt),
                    "mmac_call":float(mmac),"mmac_rsp":float(rmmac),"crc32":crc}
    if set(found)!=SHAPES:raise ValueError("Incomplete shape set")
    return [found[k] for k in sorted(found)]

def latest_sol7_session_end():
    ends=[]
    for path in PRIVATE.glob("physical-*/receipt.json"):
        try:
            r=json.loads(path.read_text())
            if r.get("ended_utc"):
                ends.append(dt.datetime.fromisoformat(r["ended_utc"]))
        except (ValueError,OSError,KeyError):pass
    return max(ends) if ends else None

def main():
    live.guard()
    if not ROM.exists() or not ELF.exists():raise SystemExit("No timing ROM/ELF")
    sha=hashlib.sha256(ROM.read_bytes()).hexdigest()
    if sha!=SHA:raise SystemExit("Timing ROM digest mismatch")
    prev=latest_sol7_session_end()
    now=dt.datetime.now(dt.timezone.utc)
    if prev and (now-prev).total_seconds()<60:
        raise SystemExit("SOL7 session gap is under 60 s; no SC64 access")
    # Global lock metadata includes non-SOL7 agents. Check before AUX preflight.
    gap_info=require_global_gap()
    started=dt.datetime.now(dt.timezone.utc)
    out=PRIVATE/("physical-timing-"+started.strftime("%Y%m%dT%H%M%SZ"))
    with sc64_session("SOL7A v7 shape clocks full-call and RSP-only, 5 shapes",
                      wait_timeout=0.0, hold_timeout=840,
                      preflight_ping=True,teardown_reboot=True) as session:
        deploy_port=live.choose_port() # URI, not serial /dev path
        out.mkdir(parents=True,exist_ok=False)
        receipt={"status":"starting","kind":"timing","rom_sha256":sha,
                 "started_utc":started.isoformat(),"lock":"sc64_session",
                 "port":deploy_port,"serial":session.port,
                 "physical_upload_performed":False,
                 "physical_measurement_taken":False,"AUX_poll_during_timing":False,
                 "global_gap_admission":gap_info,
                 "attempts":1,"frozen_prediction_commit":"2f9bac5", "data_fixture":"SOL5-v7 exact RNG order and scale/activation boundaries"}
        def save():
            (out/"receipt.json").write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n")
        save();shutil.copyfile(ROM,out/ROM.name);shutil.copyfile(ELF,out/ELF.name)
        proc=None
        try:
            cp=live.deployer_cmd(deploy_port,
                ["upload","--reboot","--save-type","sram","--no-shadow",str(ROM)],
                timeout=120)
            (out/"upload.log").write_text(cp.stdout+cp.stderr)
            receipt["upload_returncode"]=cp.returncode
            receipt["physical_upload_performed"]=cp.returncode==0
            save()
            if cp.returncode:raise RuntimeError("Upload failed; stop without retry")
            proc=live.debug_process(deploy_port)
            collected=""
            with (out/"guest_usb.log").open("w") as f:
                deadline=time.monotonic()+300
                while time.monotonic()<deadline:
                    ready,_,_=select.select([proc.stdout.fileno()],[],[],
                                            min(0.25,max(0,deadline-time.monotonic())))
                    if not ready:
                        if proc.poll() is not None:raise RuntimeError("USB listener exited")
                        continue
                    b=os.read(proc.stdout.fileno(),65536)
                    if not b:raise RuntimeError("USB listener EOF")
                    chunk=b.decode("utf-8",errors="replace")
                    f.write(chunk);f.flush();collected+=chunk
                    if any(token in collected for token in
                            ("T64SOL7,FAIL","T64BENCH,CRASH","RSP CRASH")):
                        raise RuntimeError("Guest failure/crash; no retry")
                    if END in collected:break
                else:raise TimeoutError("Missing terminal telemetry; no retry")
            receipt["shapes"]=parse(collected)
            receipt["status"]="MEASURED-PHYS PASS"
            receipt["physical_measurement_taken"]=True
            save()
            print("SOL7_TIMING_PHYSICAL_PASS",json.dumps(receipt["shapes"]),flush=True)
        except BaseException as e:
            receipt["status"]="FAILED";receipt["error"]=f"{type(e).__name__}: {e}"
            save()
            print("SOL7_TIMING_PHYSICAL_FAIL",receipt["error"],"CAPTURE",out,flush=True)
            raise
        finally:
            live.terminate_child(proc)
            receipt["ended_utc"]=dt.datetime.now(dt.timezone.utc).isoformat()
            save()
    print("SC64_SESSION_RELEASED",flush=True)
if __name__=="__main__":main()
