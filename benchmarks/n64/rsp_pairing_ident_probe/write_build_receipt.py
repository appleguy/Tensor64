#!/usr/bin/env python3
"""HOST: verify freeze, linked images and source identity; emit build receipt.

No console, emulator, GPU, capture reader, lock or network operations.
"""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import struct
import subprocess
from gen_cases import build_manifest,digest

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
PREFIX=HERE.relative_to(REPO).as_posix()
FREEZE_COMMIT="99b7462097eee380e742be5002b8f56500f69ab2"


def sha(data): return hashlib.sha256(data).hexdigest()
def file_sha(path): return sha(path.read_bytes())


def git(*args):
    return subprocess.check_output(["git","-C",str(REPO),*args],stderr=subprocess.PIPE)


def verify_freeze():
    prediction_path=HERE/"predictions.frozen.json"
    prediction=json.loads(prediction_path.read_text())
    for name in ("predictions.frozen.json","preregistration.md","gen_cases.py","oracle.py","isa.py","freeze_predictions.py"):
        if git("show",f"{FREEZE_COMMIT}:{PREFIX}/{name}")!=(HERE/name).read_bytes():
            raise ValueError("immutable freeze/input changed: "+name)
    for name,expected in prediction["model_files_sha256"].items():
        if file_sha(REPO/name)!=expected: raise ValueError("model source differs from freeze: "+name)
    for name,expected in prediction["generator_sha256"].items():
        if file_sha(HERE/name)!=expected: raise ValueError("generator source differs from freeze: "+name)
    manifest,images,outputs,traces=build_manifest()
    if digest(manifest)!=prediction["case_list_sha256"]: raise ValueError("case list differs from committed prediction")
    return prediction,manifest,images


def elf_contents(raw):
    """ELF32/64 big-endian reader, only section and symbol metadata."""
    if raw[:4]!=b"\x7fELF" or raw[5]!=2: raise ValueError("big-endian ELF required")
    if raw[4]==2:
        hdr=struct.unpack_from(">16sHHIQQQIHHHHHH",raw)
        shfmt,syfmt,expected_sh,expected_sy=">IIQQQQIIQQ",">IBBHQQ",64,24
    elif raw[4]==1:
        hdr=struct.unpack_from(">16sHHIIIIIHHHHHH",raw)
        shfmt,syfmt,expected_sh,expected_sy=">IIIIIIIIII",">IIIBBH",40,16
    else: raise ValueError("ELF class")
    shoff,shsize,shnum,shstr=hdr[6],hdr[11],hdr[12],hdr[13]
    if shsize!=expected_sh or not shnum: raise ValueError("ELF section contract")
    sections=[struct.unpack_from(shfmt,raw,shoff+i*shsize) for i in range(shnum)]
    def blob(sec):
        b=raw[sec[4]:sec[4]+sec[5]]
        if len(b)!=sec[5]: raise ValueError("ELF truncated section")
        return b
    strings=blob(sections[shstr])
    def name(table,idx):
        if idx>=len(table) or b"\0" not in table[idx:]: raise ValueError("ELF string range")
        return table[idx:table.index(b"\0",idx)].decode()
    section_map={name(strings,s[0]):dict(address=s[3],flags=s[2],type=s[1],data=blob(s) if s[1]!=8 else b"") for s in sections}
    symbols={}
    for s in sections:
        if s[1]!=2: continue
        table=blob(sections[s[6]])
        if s[9]!=expected_sy: raise ValueError("ELF symbol entry size")
        for offset in range(s[4],s[4]+s[5],s[9]):
            values=struct.unpack_from(syfmt,raw,offset)
            if raw[4]==2: n,info,other,index,value,size=values
            else: n,value,size,info,other,index=values
            symbol=name(table,n)
            if not symbol: continue
            data=b""
            if index<len(sections) and sections[index][1]!=8:
                sec=sections[index]
                relative=value-sec[3]
                if 0<=relative and relative+size<=sec[5]: data=blob(sec)[relative:relative+size]
            symbols[symbol]=dict(value=value,size=size,data=data)
    return symbols,section_map


def check_link(elf_raw,rom_raw,manifest,images):
    if rom_raw[:4]!=bytes.fromhex("80371240"): raise ValueError("ROM byte-order magic")
    symbols,sections=elf_contents(elf_raw)
    bindings={}
    for symbol,data in images.items():
        if symbol not in symbols or symbols[symbol]["data"]!=data or symbols[symbol]["size"]!=4096:
            raise ValueError("linked RSP image mismatch: "+symbol)
        if symbols[symbol]["value"]%8: raise ValueError("linked RSP alignment: "+symbol)
        bindings[symbol]=dict(address=symbols[symbol]["value"],bytes=4096,sha256=sha(data))
    # Reject known timing-restoring or SD initialization paths. USB debug
    # transport is allowed outside Count; no shared AUX handler is linked.
    for forbidden in ("sc64aux_prepare_recovery_io","sc64aux_reboot","sc64aux_init","cart_init","t64_crash_recovery_startup_gate"):
        if forbidden in symbols: raise ValueError("forbidden linked helper: "+forbidden)
    allocation_bindings={}
    for name,section in sections.items():
        if section["type"]==1 and section["flags"] & 2 and section["data"]:
            offset=rom_raw.find(section["data"])
            if offset<0: raise ValueError("ELF allocated section absent in ROM: "+name)
            allocation_bindings[name]=dict(rom_offset=offset,elf_address=section["address"],
                                           bytes=len(section["data"]),sha256=sha(section["data"]))
    if ".text" not in allocation_bindings or ".rodata" not in allocation_bindings:
        raise ValueError("ROM lacks linked text/rodata binding")
    return bindings,allocation_bindings


def write_receipt(args):
    prediction,expected_manifest,images=verify_freeze()
    manifest=json.loads(args.case_list.read_text())
    if manifest!=expected_manifest: raise ValueError("generated case list changed")
    source=git("rev-parse",args.source_commit).decode().strip()
    subprocess.run(["git","-C",str(REPO),"merge-base","--is-ancestor",FREEZE_COMMIT,source],check=True)
    sources={}
    for name in git("ls-tree","-r","--name-only",source,"--",PREFIX).decode().splitlines():
        data=(REPO/name).read_bytes()
        if git("show",f"{source}:{name}")!=data: raise ValueError("dirty/unbound owned source: "+name)
        sources[name]=sha(data)
    for name in ("main.c","recovery.c","Makefile","verify_capture.py",Path(__file__).name):
        if PREFIX+"/"+name not in sources: raise ValueError("source commit missing "+name)
    elf=args.elf.read_bytes()
    rom=args.rom.read_bytes()
    if args.build_id.encode() not in rom or b"t64_rsp_pairing_ident_v1" not in rom or digest(manifest).encode() not in rom:
        raise ValueError("linked ROM build/manifest marker absent")
    bindings,sections=check_link(elf,rom,manifest,images)
    root=args.toolchain.resolve()
    paths=["include/n64.mk","mips64-elf/include/rsp.inc","mips64-elf/include/rsp.h",
           "mips64-elf/lib/libdragon.a","mips64-elf/lib/libdragonsys.a","mips64-elf/lib/n64.ld",
           "bin/mips64-elf-gcc","bin/mips64-elf-as","bin/mips64-elf-ld","bin/mips64-elf-objcopy",
           "bin/n64tool","bin/n64elfcompress","bin/n64sym"]
    receipt=dict(schema="t64_rsp_pairing_build_receipt_v1",evidence_class="HOST",label="UNCLEAN",
                 build_utc=datetime.now(timezone.utc).isoformat(),build_id=args.build_id,
                 source_commit=source,source_files_sha256=sources,freeze_commit=FREEZE_COMMIT,
                 predictions_sha256=file_sha(HERE/"predictions.frozen.json"),
                 preregistration_sha256=file_sha(HERE/"preregistration.md"),
                 model_files_sha256=prediction["model_files_sha256"],
                 case_list_sha256=digest(manifest),case_list_path=str(args.case_list.resolve()),
                 case_list_file_sha256=file_sha(args.case_list),
                 rom_path=str(args.rom.resolve()),rom_bytes=len(rom),rom_sha256=sha(rom),
                 elf_path=str(args.elf.resolve()),elf_sha256=sha(elf),
                 rsp_images=bindings,elf_alloc_sections_in_rom=sections,
                 toolchain_root=str(root),toolchain_sha256={p:file_sha(root/p) for p in paths},
                 toolchain_version=subprocess.check_output([str(root/"bin/mips64-elf-gcc"),"--version"],text=True).splitlines()[0],
                 libdragon_revision="installed binary; exact source revision not established",
                 libdragon_preview=0,elf_compression=0,
                 build_command=args.build_command,build_log_path=str(args.build_log.resolve()),build_log_sha256=file_sha(args.build_log),
                 emulator_execution=False,physical_execution=False,gpu_training=False,
                 independent_review=False,
                 terminal_marker="T64RSPPAIR,DONE,status=passed,pairs=1078,rows=2156,crc32=<8 lower hex>",
                 interval="CP0 Count around CPU SP start through HALT observation, includes launch/polling",
                 residuals=prediction["residuals"]+[
                     "Local fail-stop recovery; no AUX service or automatic restart; Lead runner owns any later console work",
                     "Strict offline capture verifier returns HOST/UNBOUND; no hardware identity or ROM readback inferred",
                     "Standard libdragon startup/library source-to-binary lineage not fully established; no ROM was executed"])
    with args.output.open("x") as f: f.write(json.dumps(receipt,indent=2,sort_keys=True)+"\n")
    print(json.dumps({k:receipt[k] for k in ("evidence_class","build_id","source_commit","freeze_commit","rom_sha256","elf_sha256","case_list_sha256")},indent=2))
    print("HOST: verified",len(bindings),"linked RSP images; receipt SHA256",file_sha(args.output))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--check-freeze",action="store_true")
    p.add_argument("--source-commit")
    p.add_argument("--build-id")
    p.add_argument("--rom",type=Path)
    p.add_argument("--elf",type=Path)
    p.add_argument("--case-list",type=Path)
    p.add_argument("--toolchain",type=Path)
    p.add_argument("--build-log",type=Path)
    p.add_argument("--build-command")
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    if a.check_freeze:
        _,m,_=verify_freeze()
        print("HOST: committed freeze verified;",len(m["cases"]),"cases;",digest(m))
    else:
        if any(getattr(a,k) is None for k in ("source_commit","build_id","rom","elf","case_list","toolchain","build_log","build_command","output")):
            p.error("receipt mode requires all source/build/artifact arguments")
        write_receipt(a)
