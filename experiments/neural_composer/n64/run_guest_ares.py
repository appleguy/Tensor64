"""Bounded, isolated Ares guest-smoke capture with SRAM checkpoint extraction.

No physical N64 access. All capture contents remain private. Ares saves
SRAM on system unload; prefer a GUI/AppleEvent quit to SIGTERM. Ares can
still fail to save; absence is inconclusive.
"""
from __future__ import annotations
import argparse
import hashlib
from pathlib import Path
import subprocess
import time
import json


def run(rom:Path,output:Path,*,seconds:int=18,
        model_export:Path|None=None,vectors:Path|None=None,
        seed:int|None=None,bars:int|None=None):
    if seconds<5 or seconds>60:
        raise ValueError("only bounded emulator runs")
    output.mkdir(parents=True,exist_ok=True)
    staged=output/"test.z64"
    raw=bytearray(rom.read_bytes())
    raw[59:62]=b"NZL"
    staged.write_bytes(raw)
    ram=output/"test.ram"
    ram.unlink(missing_ok=True)
    log=output/"ares.log"
    cmd=[
        "/Applications/ares.app/Contents/MacOS/ares",
        "--system","Nintendo 64","--no-file-prompt",
        "--setting","Audio/Driver=None",
        "--setting","Video/Driver=Metal",
        "--setting","Video/Blocking=false",
        "--setting","Input/Defocus=Block",
        "--setting","Nintendo64/ExpansionPak=true",staged.name,
    ]
    # Isolated launcher must not send Quit to somebody else's Ares session.
    existing=subprocess.run(["pgrep","-f","/Applications/ares.app/Contents/MacOS/ares"],
                            capture_output=True,text=True)
    if existing.returncode==0 and existing.stdout.strip():
        raise RuntimeError("another Ares process already exists; cannot safely send Quit")
    with log.open("w") as f:
        proc=subprocess.Popen(cmd,cwd=output,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    quit_result=None
    stop_method="already_exited"
    try:
        time.sleep(seconds)
    finally:
        if proc.poll() is None:
            # AppleEvent invokes Ares's unload/save lifecycle. Must only run
            # when we own the sole Ares process.
            try:
                q=subprocess.run(["/usr/bin/osascript","-e",
                          'tell application id "dev.ares.ares" to quit'],
                          capture_output=True,text=True,timeout=8)
                quit_result={"returncode":q.returncode,"stderr":q.stderr[:500]}
                stop_method="appleevent_quit" if q.returncode==0 else "appleevent_quit_error"
            except subprocess.TimeoutExpired:
                quit_result={"error":"appleevent_request_timeout"}
                stop_method="appleevent_timeout"
            try: proc.wait(timeout=25)
            except subprocess.TimeoutExpired:
                stop_method="sigterm_fallback"
                proc.terminate()
                try:proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    stop_method="sigkill_fallback"
                    proc.kill();proc.wait()
            if proc.returncode==0 and stop_method=="appleevent_quit_error":
                # Ares may quit cleanly while AppleScript reports -128
                # ("user canceled") because the target disappears before
                # the AppleEvent reply arrives. Preserve that original error.
                stop_method="appleevent_requested_clean_exit"
    answer={
        "stop_method":stop_method,
        "appleevent_quit":quit_result,
        "evidence_class":"ARES_EMULATOR",
        "guest_rom_sha256":hashlib.sha256(staged.read_bytes()).hexdigest(),
        "emulator_exit_code":proc.returncode,
        "ram_exists":ram.exists(),
        "ram_size":ram.stat().st_size if ram.exists() else None,
    }
    if ram.is_file():
        data=ram.read_bytes()
        answer["ram_sha256"]=hashlib.sha256(data).hexdigest()
        answer["magic"]=data[:8].decode("ascii",errors="replace")
        if data[:8]==b"T64RSPST":
            answer["checkpoint"]=int.from_bytes(data[8:12],"big")
        elif data[:8] in (b"T64NCG1\0", b"T64NCG2\0"):
            if model_export is None or vectors is None:
                answer["conclusion"]="guest_model_export_and_vectors_required"
            else:
                try:
                    from .guest_gru_verify import verify as verify_gru
                    answer["numeric_result"]=verify_gru(data,model_export,vectors)
                    answer["conclusion"]="guest_numerical_pass"
                except Exception as exc:
                    answer["conclusion"]="guest_numerical_fail"
                    answer["error"]=str(exc)
        elif data[:8]==b"T64NCA1\0":
            if seed is None or bars is None:
                answer["conclusion"]="guest_audio_expected_seed_required"
            else:
                try:
                    from ..audition import verify_audition_record
                    answer["evidence"]=verify_audition_record(data,seed=seed,bars=bars)
                    answer["conclusion"]=("guest_audio_pass"
                        if answer["evidence"]["match"]
                        else "guest_audio_checksum_mismatch")
                except Exception as exc:
                    answer["conclusion"]="guest_audio_fail"
                    answer["error"]=str(exc)
        elif data[:8] in (b"T64RSPT1",b"T64RSPT2"):
            try:
                from .guest_verify import verify
                answer["numeric_result"]=verify(data)
                answer["conclusion"]=("guest_numerical_pass" if answer["numeric_result"]["independently_checked"] else "guest_selfcheck_only")
            except Exception as exc:
                answer["conclusion"]="guest_numerical_fail"
                answer["error"]=str(exc)
        else:
            answer["conclusion"]="missing_guest_evidence"
    else:
        answer["conclusion"]="SRAM_not_persisted"
    (output/"result.json").write_text(json.dumps(answer,indent=2,sort_keys=True)+"\n")
    print(json.dumps(answer,indent=2,sort_keys=True),flush=True)
    return answer


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("rom",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--seconds",type=int,default=18)
    p.add_argument("--model-export",type=Path)
    p.add_argument("--vectors",type=Path)
    p.add_argument("--seed",type=int)
    p.add_argument("--bars",type=int)
    args=p.parse_args()
    run(args.rom.resolve(),args.out.resolve(),seconds=args.seconds,
        model_export=args.model_export.resolve() if args.model_export else None,
        vectors=args.vectors.resolve() if args.vectors else None,
        seed=args.seed,bars=args.bars)
