#!/usr/bin/env python3
"""Create-only native build. Never accesses console, SC64, GPU or WRX80."""
from __future__ import annotations
import argparse, hashlib, json, os, shutil, subprocess, tempfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/"benchmarks/n64/resident_block_rsp_v2"
INPUTS=[SRC/n for n in ("Makefile","main.c","rb_math.c","rb_math.h","attention_ref.c","attention_ref.h","rsp_scaled_i4.S","rsp_attention_kv.S")]+[
        ROOT/"benchmarks/n64/hardware_telemetry.c",ROOT/"benchmarks/n64/hardware_telemetry.h",ROOT/"benchmarks/n64/rsp/gemv_i4.h",
        ROOT/"benchmarks/n64/crash_recovery.c",ROOT/"benchmarks/n64/crash_recovery.h",
        ROOT/"benchmarks/n64/sc64aux.c",ROOT/"benchmarks/n64/sc64aux.h"]
def sha(p:Path)->str:return hashlib.sha256(p.read_bytes()).hexdigest()
def main()->None:
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output",type=Path,required=True)
    p.add_argument("--n64-inst",type=Path,default=Path.home()/".local/share/n64-toolchain")
    a=p.parse_args();subprocess.run([str(ROOT/"scripts/check_upstream_main_only.sh")],cwd=ROOT,check=True)
    hashes={str(f.relative_to(ROOT)):sha(f) for f in INPUTS}
    fingerprint=hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest()
    build_id="t64rom1:rb2"+fingerprint[:20]
    out=a.output.expanduser().resolve();out.mkdir(parents=True,exist_ok=False)
    inst=a.n64_inst.expanduser().resolve()
    if not (inst/"bin/n64tool").is_file():raise RuntimeError("native toolchain absent")
    env=dict(os.environ,N64_INST=str(inst));env["PATH"]=str(inst/"bin")+os.pathsep+env.get("PATH","")
    rom=out/"resident_block_rsp_v2.z64";elf=out/"resident_block_rsp_v2.elf"
    # libdragon make patterns cannot parse a SOURCE_DIR containing spaces.
    # Stage only the pinned source inputs in a unique temporary build root.
    with tempfile.TemporaryDirectory(prefix="t64-resident-rsp-v2-") as scratch:
        staged=Path(scratch)/"source";work=Path(scratch)/"work";work.mkdir()
        for f in INPUTS:
            dest=staged/f.relative_to(ROOT);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(f,dest)
        subprocess.run(["make","-f",str(staged/"benchmarks/n64/resident_block_rsp_v2/Makefile"),"-j4",
                        f"PROJECT_ROOT={staged}",f"ROM_BUILD_ID={build_id}","all"],cwd=work,env=env,check=True)
        shutil.copyfile(work/rom.name,rom);shutil.copyfile(work/"obj"/elf.name,elf)
        shutil.copytree(work,out/"build")
    subprocess.run(["python3",str(ROOT/"benchmarks/n64/patch_telemetry_rom_header.py"),str(rom)],check=True)
    data=bytearray(rom.read_bytes());data[:4]=bytes.fromhex("801f0705");rom.write_bytes(data)
    if data[0x3b:0x3e]!=b"NZL" or build_id.encode() not in data:raise RuntimeError("ROM identity/header absent")
    # Catch edits made by another agent while the build was running.
    if hashes!={str(f.relative_to(ROOT)):sha(f) for f in INPUTS}:raise RuntimeError("source changed during build")
    meta={"schema":"tensor64-resident-rsp-block-build-v2","rom_build_id":build_id,"rom_sha256":sha(rom),
        "elf_sha256":sha(elf),"rom_bytes":len(data),"source_sha256":hashes,
        "commit_sha":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
        "source_fingerprint":fingerprint,"gcc":subprocess.check_output([str(inst/"bin/mips64-elf-gcc"),"--version"],text=True).splitlines()[0],
        "n64_mk_sha256":sha(inst/"include/n64.mk"),"libdragon_sha256":sha(inst/"mips64-elf/lib/libdragon.a"),
        "numerical_contract":"INT4 full signed32 dot; Q0.15 scales, tile floor(D*S/512), RSP Q6 sum; 13-bit dynamic activation; RSP INT8 K/V dots, CPU stable FP32 softmax, block-floating 15-bit weights; exact fixed-contract CPU reference",
        "kv_bits":8,"kv_variants":["independent","shared"],"scale_q":15,"linear_output_q":6,"physical_upload_performed":False,
        "physical_measurement_taken":False,"synthetic_weights":True,"warmups":1,
        "cflags":"-O2 -fno-fast-math -ffp-contract=off","console_timing_verified":False}
    (out/"manifest.json").write_text(json.dumps(meta,indent=2,sort_keys=True)+"\n")
    print(json.dumps({"ROM":str(rom),"ELF":str(elf),"manifest":str(out/"manifest.json"),"ROM_SHA256":meta["rom_sha256"],"build_only":True},indent=2),flush=True)
if __name__=="__main__":main()
