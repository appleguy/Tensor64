#!/usr/bin/env python3
"""One SOL5 v7 in-ROM control, using original pinned v7 ROM, no rebuild.
Identical shape fixture randomization is used by sol7a_timing_guest.c.
All SC64 operations held by sc64_session, fail-closed; no retries.
"""
from __future__ import annotations
import datetime as dt, hashlib, json, os, re, select, shutil, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"scripts"))
import sc64_live as live
from sc64_lock import sc64_session
from sol7a_global_gap import require_global_gap
SRC=Path("/Volumes/NVM/Tensor64-Private/working/sol6_gemv_eval/shape_bench/sol5_v7")
ROM=SRC/"sol6_shape_bench.z64"
SHA="ee56669ada6040e713ef5675e4e20507d2ca514f444acba10bb2e811bf38f2e1"
PRIVATE=Path("/Volumes/NVM/Tensor64-Private/working/sol7_gemv")
SHAPES=((512,512),(128,512),(1024,512),(512,1024),(8192,128),(8192,512))
ROW=re.compile(r"T64SHAPE,GEMV,variant=sol5,rows=(\d+),cols=(\d+),k=(\d+),reps=(\d+),ticks_min=(\d+),ticks_med=(\d+),ticks_max=(\d+),mmac_med=([0-9.]+),ticks_rsp_med=(\d+),mismatch_rows=(\d+),first_bad_row=(-?\d+),crc32=([0-9a-f]+),guards=(\d+)")
END="T64SHAPE,DONE,pass=1"
def parse(text):
    if END not in text or "T64SHAPE,ERROR" in text or "T64BENCH,CRASH" in text or "RSP CRASH" in text:
        raise ValueError("Control guest failed or terminal missing")
    matches=ROW.findall(text)
    if len(matches)!=6:raise ValueError(f"Expected 6 SOL5 v7 shapes, got {len(matches)}")
    seen={}
    for a in matches:
        r,c,k,reps,lo,med,hi,mmac,rmed,bad,first,crc,guard=a
        key=(int(r),int(c))
        if key in seen or key not in SHAPES or int(k)!=int(c)//64:
            raise ValueError("Invalid shape or duplicate")
        if int(bad)!=0 or guard!="1" or int(med)<=0 or int(rmed)<=0 or int(reps)<1:
            raise ValueError("Bad guard/exactness or counter")
        seen[key]={"rows":int(r),"cols":int(c),"reps":int(reps),
                   "mmac_call":float(mmac),"rsp_ticks_med":int(rmed),
                   "ticks_med":int(med),"crc32":crc}
    if set(seen)!=set(SHAPES):raise ValueError("Missing shapes")
    return [seen[k] for k in SHAPES]
def main():
    live.guard()
    if not ROM.is_file():raise SystemExit("Missing original SOL5 v7 ROM")
    sha=hashlib.sha256(ROM.read_bytes()).hexdigest()
    manifest=json.loads((SRC/"manifest.json").read_text())
    if sha!=SHA or sha!=manifest.get("rom_sha256") or manifest.get("variant")!="sol5":
        raise SystemExit("Historical control ROM digest/identity differs")
    # Physical pilot and other agents all update the same lock inode.
    # Deny before even running SC64 AUX preflight if global cooldown is short.
    gap_info=require_global_gap()
    ts=dt.datetime.now(dt.timezone.utc)
    out=PRIVATE/("physical-control-sol5-v7-"+ts.strftime("%Y%m%dT%H%M%SZ"))
    with sc64_session("SOL7 matching SOL5-v7 physical shape control",
                      wait_timeout=0,hold_timeout=840,
                      preflight_ping=True,teardown_reboot=True) as session:
        port=live.choose_port()
        out.mkdir(parents=True,exist_ok=False)
        rec={"status":"starting","kind":"control_sol5_v7",
             "rom_sha256":sha,"started_utc":ts.isoformat(),
             "prediction_commit":"2f9bac5","port":port,
             "physical_upload_performed":False,"physical_measurement_taken":False,
             "global_gap_admission":gap_info,
             "one_attempt":True,"no_aux_poll_during_execution":True}
        def save(): (out/"receipt.json").write_text(json.dumps(rec,indent=2,sort_keys=True)+"\n")
        save()
        shutil.copyfile(ROM,out/"sol5_v7.z64")
        shutil.copyfile(SRC/"manifest.json",out/"manifest_sol5_v7.json")
        proc=None
        try:
            cp=live.deployer_cmd(port,
                ["upload","--reboot","--save-type","sram","--no-shadow",str(ROM)],
                timeout=120)
            (out/"upload.log").write_text(cp.stdout+cp.stderr)
            rec["physical_upload_performed"]=cp.returncode==0
            rec["upload_returncode"]=cp.returncode;save()
            if cp.returncode:raise RuntimeError("SOL5 control upload failed")
            proc=live.debug_process(port)
            collected=""
            deadline=time.monotonic()+360
            with (out/"guest_usb.log").open("w") as f:
                while time.monotonic()<deadline:
                    ready,_,_=select.select([proc.stdout.fileno()],[],[],
                        max(0,min(0.25,deadline-time.monotonic())))
                    if not ready:
                        if proc.poll() is not None:raise RuntimeError("Listener exit")
                        continue
                    b=os.read(proc.stdout.fileno(),65536)
                    if not b:raise RuntimeError("Listener EOF")
                    chunk=b.decode("utf-8",errors="replace")
                    f.write(chunk);f.flush();collected+=chunk
                    if any(x in collected for x in ("T64BENCH,CRASH","RSP CRASH","T64SHAPE,ERROR")):
                        raise RuntimeError("SOL5 guest failed; no retry")
                    if END in collected:break
                else:raise TimeoutError("SOL5 terminal missing, no retry")
            rec["shapes"]=parse(collected)
            rec["status"]="MEASURED-PHYS PASS"
            rec["physical_measurement_taken"]=True
            save()
            print("SOL5_V7_CONTROL_PHYSICAL_PASS",json.dumps(rec["shapes"]),flush=True)
        except BaseException as e:
            rec["status"]="FAILED";rec["error"]=f"{type(e).__name__}: {e}";save()
            print("SOL5_V7_CONTROL_PHYSICAL_FAIL",rec["error"],"CAPTURE",out,flush=True)
            raise
        finally:
            live.terminate_child(proc)
            rec["ended_utc"]=dt.datetime.now(dt.timezone.utc).isoformat();save()
    print("SC64_SESSION_RELEASED",flush=True)
if __name__=="__main__":main()
