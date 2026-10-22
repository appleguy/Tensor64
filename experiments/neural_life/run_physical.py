#!/usr/bin/env python3
"""Brief, guarded physical N64 frame-telemetry capture. Never runs without --run.

Host/tool provenance is recorded separately. This runner does not measure
independent RSP/RDP utilization, and never silently preempts another SC64 owner.
"""
from __future__ import annotations

import re
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from sc64_lock import sc64_session  # noqa: E402
import sc64_live as live  # noqa: E402


def reader(p: subprocess.Popen, q: queue.Queue[str | None]) -> None:
    assert p.stdout is not None
    for line in p.stdout:
        q.put(line)
    q.put(None)


def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rom", type=Path, default=Path(__file__).resolve().parent/"neural_life_long_v5.z64")
    parser.add_argument("--output", type=Path, required=True, help="New directory in private capture store")
    parser.add_argument("--run", action="store_true", help="Explicitly authorize brief console upload and reboot")
    parser.add_argument("--seconds", type=int, default=18)
    parser.add_argument("--expected-sha256", required=True)
    args=parser.parse_args()
    if not 10 <= args.seconds <= 900: parser.error("--seconds must be 10..900")
    rom=args.rom.resolve()
    if not rom.is_file(): parser.error(f"missing ROM: {rom}")
    sha=hashlib.sha256(rom.read_bytes()).hexdigest()
    if sha != args.expected_sha256: parser.error("ROM SHA256 mismatch")
    out=args.output.resolve()
    private_root=Path("/Volumes/NVM/Tensor64-Private/working").resolve()
    if not out.is_relative_to(private_root): parser.error("capture output must be in Tensor64-Private/working")
    if out.exists(): parser.error("refusing to overwrite a prior capture")
    print(json.dumps({"rom":str(rom),"sha256":sha,"output":str(out),
                      "seconds":args.seconds,"will_upload":args.run},indent=2),flush=True)
    if not args.run:
        print("DRY RUN; no hardware was touched. Use --run only after the console owner releases the slot.")
        return 0
    live.guard()
    meta={"schema":"t64_neural_life_physical_v1","rom_sha256":sha,"host":os.uname().nodename,
          "duration_requested_s":args.seconds,"status":"starting"}
    proc=None
    # Never queue behind an unowned active job: fail quickly and leave it untouched.
    with sc64_session("Neural Life bounded graphics capture",
                      wait_timeout=1.0,hold_timeout=max(150.0,args.seconds+75.0),
                      preflight_ping=True,teardown_reboot=True) as session:
        out.mkdir(parents=True,exist_ok=False)
        def store():
            tmp=out/"meta.json.tmp"
            tmp.write_text(json.dumps(meta,indent=2,sort_keys=True)+"\n")
            tmp.replace(out/"meta.json")
        meta["start_utc"]=dt.datetime.now(dt.timezone.utc).isoformat()
        meta["console_identity"]=session.identify()
        store()
        try:
            port=live.choose_port()
            meta["port"]=port
            result=live.deployer_cmd(port,["upload","--reboot","--save-type","sram","--no-shadow",str(rom)],timeout=120)
            (out/"upload.log").write_text(result.stdout+result.stderr)
            if result.returncode: raise RuntimeError("ROM upload failed; see upload.log")
            meta["uploaded"]=True
            proc=live.debug_process(port)
            events:queue.Queue[str | None]=queue.Queue()
            threading.Thread(target=reader,args=(proc,events),daemon=True).start()
            deadline=time.monotonic()+args.seconds
            with (out/"usb_log.txt").open("w") as log:
                while time.monotonic()<deadline:
                    try: line=events.get(timeout=min(1.0,max(.001,deadline-time.monotonic())))
                    except queue.Empty: continue
                    if line is None: break
                    log.write(dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds")+" "+line)
                    log.flush()
                    if "LIFE,PIX,row=" not in line: print(line,end="",flush=True)
                    if "LIFE,PIX_CAPTURE_DONE" in line or "LIFE_RSP,PASS" in line:
                        # Stop as soon as complete numerical evidence exists,
                        # then return the shared console to the other lanes.
                        break
                    if "T64BENCH,CRASH" in line or "LIFE,ERROR" in line:
                        meta["status"]="crashed"
                        break
            if meta["status"]=="starting":
                usb=(out/"usb_log.txt").read_text(errors="replace")
                if "series" in rom.stem:
                    has_series=("LIFE,SERIES_END,count=4" in usb and
                                "LIFE,PIX_CAPTURE_DONE" in usb and
                                usb.count("LIFE,PIX_END,")==4)
                    meta["status"]="captured" if has_series else "incomplete"
                else:
                    if rom.name=="e2e_decoder_v1.z64":
                        # Historical video-enabled SOL5 benchmark used for a
                        # bounded TV-visible A/B control. It is allowed to
                        # reach its completed idle HUD, and must stay on until
                        # the requested observation window expires.
                        progress=[int(v) for v in re.findall(r"SOL5,p=\d+,prefill=(\d+)/",usb)]
                        meta["status"]="captured" if len(progress)>=3 and all(b>a for a,b in zip(progress,progress[1:])) else "incomplete"
                    elif "LIFE_RSP,CASE" in usb or "LIFE_RSP,PASS" in usb:
                        # Standalone RSP numerical guest: sixteen distinct
                        # true DMA+microcode executions, every output checked.
                        # Do not call it passed based on mere guest startup.
                        cases=re.findall(r"LIFE_RSP,CASE,index=(\d+),[^\n]*errors=(\d+)",usb)
                        ids=[int(i) for i,_ in cases]
                        good=(len(cases)==16 and ids==list(range(16)) and
                              all(int(err)==0 for _,err in cases) and
                              "LIFE_RSP,PASS" in usb and "LIFE_RSP,FAIL" not in usb)
                        meta["status"]="captured" if good else "incomplete"
                    elif "LIFE,VI_HEARTBEAT" in usb:
                        # CPU/VI proof emits no RDP frame markers by design.
                        heartbeat=[int(v) for v in re.findall(r"LIFE,VI_HEARTBEAT,tick=(\d+)",usb)]
                        valid=len(heartbeat)>=3 and all(b>a for a,b in zip(heartbeat,heartbeat[1:]))
                        meta["status"]="captured" if valid else "incomplete"
                    elif "LIFE,CPU_ART_FRAME" in usb:
                        # A debug listener may attach after one-shot START logs.
                        # Detect from repeated progress rows, not ROM filename.
                        art=[int(v) for v in re.findall(r"LIFE,CPU_ART_FRAME,frames=(\d+)",usb)]
                        valid=len(art)>=3 and all(b>a for a,b in zip(art,art[1:]))
                        meta["status"]="captured" if valid else "incomplete"
                    else:
                        required="LIFE,PIX_CAPTURE_DONE" if "capture" in rom.stem else "LIFE,FRAME"
                        meta["status"]="captured" if required in usb else "incomplete"
        except BaseException as exc:
            meta.update(status="failed",error=f"{type(exc).__name__}: {exc}")
            raise
        finally:
            live.terminate_child(proc)
            meta["end_utc"]=dt.datetime.now(dt.timezone.utc).isoformat()
            meta["teardown"]="sc64_session guaranteed AUX reboot"
            store()
    return 0 if meta["status"]=="captured" else 1

if __name__=="__main__":raise SystemExit(main())
