#!/usr/bin/env python3
"""Opt-in, fail-closed v2 real-N64 experiment batch.

Never auto-queues behind W7. The operator must FIRST check the lead's current
reserved hardware slot and its release, then explicitly pass BOTH --run and
--owner-released. A free file lock alone is not an ownership release.
Each variant uses its own independent sc64_session through run_physical.py,
followed by offline validation. Any failure aborts the batch, preserving
private evidence. No power cycling of another agent's guest.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys

HERE=Path(__file__).resolve().parent
PRIVATE=Path("/Volumes/NVM/Tensor64-Private/working")

def checked_matrix(path:Path,rom_root:Path=HERE):
    manifest=json.loads(path.read_text())
    if manifest.get("schema")!="neural_dream_v2_matrix":
        raise ValueError("unexpected ROM manifest version")
    rows=manifest.get("variants",[])
    if not rows or len(rows)!=len({r["name"] for r in rows}):
        raise ValueError("missing or duplicated ROMs")
    for r in rows:
        if set(r)-{"name","rom","build_dir","flags","sha256","bytes"}:
            raise ValueError("unexpected manifest keys")
        if "/" in r["rom"] or "\\" in r["rom"]:
            raise ValueError("ROM path may not escape isolated build directory")
        rom=rom_root/r["rom"]
        if not rom.is_file() or hashlib.sha256(rom.read_bytes()).hexdigest()!=r["sha256"]:
            raise ValueError(f"ROM missing or SHA mismatch: {r['name']}")
    return {r["name"]:r for r in rows}

def owner_active():
    """Find actual hardware executables, not prompt text mentioning hardware.

    Process IDs are checked against the executable class. E.g., an idle Claude
    lead process mentioning run_w7_overlap... in its narrative command line
    is not a physical job. Ignore exactly this batch runner's own PID.
    """
    output=subprocess.run(["ps","-axo","pid=,comm=,args="],check=True,
                          text=True,capture_output=True).stdout
    unsafe=[]
    for line in output.splitlines():
        parts=line.strip().split(None,2)
        if len(parts)!=3 or not parts[0].isdigit():
            continue
        pid,executable,cmd=int(parts[0]),parts[1],parts[2]
        if pid==os.getpid():continue
        basename=Path(executable).name.lower()
        if basename=="sc64deployer" and re.search(r"(?:^|\s)debug(?:\s|$)",cmd):
            unsafe.append(f"{pid}: {cmd[:200]}")
            continue
        if not basename.startswith("python"):continue
        try:
            argv=shlex.split(cmd)
        except ValueError:
            argv=cmd.split()
        for token in argv[1:]:
            script=Path(token).name
            if (script in ("run_physical.py","run_matrix_physical.py",
                           "sc64_console_reset.py") or
                re.fullmatch(r"run_\w+_physical\.py",script)):
                unsafe.append(f"{pid}: {cmd[:200]}")
                break
    return unsafe

def release_console_after_batch(parent:Path, had_hardware_attempt:bool):
    """Explicit final locked AUX reboot and identify, including failed batches.

    This runs only while the *original* owner-release admission still applies.
    We do not reset a new owner's ROM: active jobs prevent the operation, and
    the final reset utility reacquires the shared lock with a 1-second
    deadline. Acknowledged SC64 firmware identity is NOT HDMI verification.
    """
    result={"status":"not_attempted","evidence":"SC64-AUX-REBOOT-AND-IDENTIFY-NOT-HDMI",
            "time_utc":dt.datetime.now(dt.timezone.utc).isoformat()}
    if not had_hardware_attempt:
        result["status"]="no_hardware_attempt"
        return result
    try:
        blockers=owner_active()
        if blockers:
            result.update(status="skipped_other_owner_active",blockers=blockers)
            return result
        command=[sys.executable,str(HERE.parent.parent/"scripts"/"sc64_console_reset.py"),
                 "--wait-timeout","1","--timeout","5","--retries","3"]
        proc=subprocess.run(command,cwd=HERE.parent.parent,capture_output=True,
                            text=True,timeout=35)
        log=proc.stdout+"\n"+proc.stderr
        (parent/"console_cleanup.log").write_text(log)
        result["exit_code"]=proc.returncode
        result["log_name"]="console_cleanup.log"
        confirmed=(proc.returncode==0 and
                   "SUCCESS: Console reset and verified responsive" in log and
                   "Console responsive! Identify: SC64 identify:" in log)
        result["status"]="sc64_reset_identified" if confirmed else "failed_or_unverified"
    except Exception as exc:
        result.update(status="failed_or_unverified",
                      error=f"{type(exc).__name__}: {exc}")
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--matrix",type=Path,default=HERE/"build-matrix"/"manifest.json")
    p.add_argument("--variants",default="full,2d_only,3d_only,nca_frozen,palette_static,nca_period6,tex_period6,both_period6,bg_fast,bg_fast_2d,fenced,staged_fence,coral64,caustic_full,ultraviolet,bioluminescent,lowmesh")
    p.add_argument("--seconds",type=int,default=16)
    p.add_argument("--run",action="store_true")
    p.add_argument("--owner-released",action="store_true",help="explicit confirmation from CURRENT console owner that their queue has ended")
    p.add_argument("--prefix",default="neural-dream-matrix-v2")
    a=p.parse_args()
    if not (12<=a.seconds<=40):p.error("--seconds must be 12..40")
    if not re.fullmatch(r"[a-z0-9-]+",a.prefix):p.error("prefix restricted to a-z0-9-")
    matrix=checked_matrix(a.matrix)
    names=a.variants.split(",")
    if not names or len(set(names))!=len(names) or any(n not in matrix for n in names):
        p.error("variants must be unique, comma-separated names in checked matrix")
    rows=[matrix[n] for n in names]
    print(json.dumps({"evidence":"DRY-RUN-NO-CONSOLE" if not a.run else "CONSOLE-REQUEST",
                       "variants":[{"name":r["name"],"sha256":r["sha256"]} for r in rows],
                       "seconds_per_run":a.seconds,
                       "requires_external_owner_release":True},indent=2),flush=True)
    if not a.run:
        print("DRY RUN ONLY; no console actions. --run --owner-released required.",flush=True)
        return 0
    if not a.owner_released:
        p.error("Cannot use the console without explicit owner release confirmation")
    running=owner_active()
    if running:
        p.error(f"Active physical/SC64 debug jobs: {running}. Stop this batch; NEVER terminate those jobs.")
    if not PRIVATE.is_dir():p.error("private evidence volume not mounted")

    batch_id=dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    parent=PRIVATE/f"{a.prefix}-{batch_id}"
    parent.mkdir(exist_ok=False)
    (parent/"matrix_input.json").write_text(json.dumps({"source_manifest":str(a.matrix),
         "variants":rows,"start_utc":dt.datetime.now(dt.timezone.utc).isoformat()},indent=2)+"\n")
    sys.path.insert(0,str(HERE))
    from verify_profile import analyze
    summaries=[]
    failure_reason=None
    attempted_hardware=False
    cleanup={"status":"not_started"}
    try:
        for row in rows:
            # Do not race another owner's intervening preemption/acquisition.
            active=owner_active()
            if active:
                raise RuntimeError(f"SC64 admission blocked by process identity: {active}")
            capture=parent/row["name"]
            args=[sys.executable,str(HERE/"run_physical.py"),
                  "--rom",str(HERE/row["rom"]),"--expected-sha256",row["sha256"],
                  "--output",str(capture),"--seconds",str(a.seconds),"--run"]
            attempted_hardware=True
            with (parent/f"{row['name']}.launcher.log").open("w") as log:
                result=subprocess.run(args,text=True,cwd=HERE,stdout=log,stderr=subprocess.STDOUT)
            if result.returncode:raise RuntimeError(f"physical session {row['name']} failed; preserved its evidence")
            report=analyze(capture,row["sha256"],min_blocks=2)
            expected={
                "scene":row["flags"]["DREAM_SCENE"],
                "family":row["flags"]["DREAM_FAMILY"],
                "upscale":row["flags"]["DREAM_UPSCALE"],
                "bgtex":row["flags"]["DREAM_BG_TEX"],
                "nca":row["flags"]["DREAM_NCA_ENABLE"],
                "palette":row["flags"]["DREAM_PALETTE_CYCLE"],
                "fence":row["flags"]["DREAM_SYNC_FENCE"],
                "staged":row["flags"]["DREAM_STAGED_FENCE"],
                "palette_style":row["flags"]["DREAM_PALETTE_STYLE"],
                "nca_period":row["flags"]["DREAM_NCA_PERIOD"],
                "tex_period":row["flags"]["DREAM_TEX_PERIOD"],
                "bg_fast":row["flags"]["DREAM_BG_FAST"],
                "anchor_q8":row["flags"]["DREAM_ANCHOR_Q8"]
            }
            if report["config"]!=expected:
                raise RuntimeError(f"guest telemetry contract diverged for {row['name']}: {report['config']} vs {expected}")
            (parent/f"{row['name']}.verified.json").write_text(json.dumps(report,indent=2)+"\n")
            summaries.append({"name":row["name"],"fps":report["timestamp_frame_fps"],
                              "interval_us":report["interval_us"],"rom_sha256":row["sha256"]})
            (parent/"progress.json").write_text(json.dumps(summaries,indent=2)+"\n")
            print(f"PASS {row['name']}: {report['timestamp_frame_fps']} host-observed FPS",flush=True)
    except Exception as exc:
        failure_reason=f"{type(exc).__name__}: {exc}"
        raise
    finally:
        cleanup=release_console_after_batch(parent,attempted_hardware)
        if attempted_hardware and cleanup["status"]!="sc64_reset_identified" and failure_reason is None:
            failure_reason="Final SC64 cleanup was not verified"
        (parent/"summary.json").write_text(json.dumps({
            "batch_id":batch_id, "completed":summaries,
            "requested_names":names,"finished_utc":dt.datetime.now(dt.timezone.utc).isoformat(),
            "complete":len(summaries)==len(rows) and failure_reason is None,
            "failure_reason":failure_reason,
            "console_cleanup":cleanup},indent=2)+"\n")
    if attempted_hardware and cleanup["status"]!="sc64_reset_identified":
        raise RuntimeError(f"Final console release unverified: {cleanup}. Preserve evidence and notify owner.")
    return 0

if __name__=="__main__":raise SystemExit(main())
