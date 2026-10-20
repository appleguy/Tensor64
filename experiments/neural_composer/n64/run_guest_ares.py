"""Bounded, isolated Ares guest-smoke capture with SRAM checkpoint extraction.

No physical N64 access. All capture contents remain private. SIGTERM may
not persist .ram on some Ares runs; absence is explicitly inconclusive.
"""
from __future__ import annotations
import argparse
import hashlib
from pathlib import Path
import subprocess
import time
import json


def run(rom:Path,output:Path,*,seconds:int=18):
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
    with log.open("w") as f:
        proc=subprocess.Popen(cmd,cwd=output,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
    try:
        time.sleep(seconds)
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:proc.wait(timeout=7)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
    answer={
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
    args=p.parse_args()
    run(args.rom.resolve(),args.out.resolve(),seconds=args.seconds)
