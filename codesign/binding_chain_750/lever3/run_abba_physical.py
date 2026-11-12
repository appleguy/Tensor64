#!/usr/bin/env python3
"""Protected VSum ABBA runner for the authorized physical hardware seat ONLY.

Default is read-only plan/preflight. --execute refuses to contact SC64 unless
a separate emulator receipt proves 128/128 actual RSP-vs-C exactness.
This coding lane must NEVER use --execute.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
PRIVATE=Path("/Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom")
BANK=PRIVATE/"exp-e1/sol11_bank.bin"
EXPECTED=PRIVATE/"expected-t75.txt"
VERIFY_ROM=PRIVATE/"sd_verify_build/sd_file_verify.z64"
BANK_SHA="ab2179bc8beaee0e460eed67199647ee2a99a279d41a135053617fe063205cdc"
EXPECTED_SHA="b897aa0165ea44a75c0929b1402359ccb2b1c41dd2f9b95e1e3a89823b7930dd"
ARMS=(("A1","off"),("B1","on"),("B2","on"),("A2","off"))

def sha256(file):
    h=hashlib.sha256()
    with file.open("rb") as fp:
        for b in iter(lambda:fp.read(1<<20),b""):
            h.update(b)
    return h.hexdigest()

def preflight(output):
    if output.exists(): raise ValueError("ABBA output already exists: "+str(output))
    if not output.is_relative_to(Path("/Volumes/NVM/Tensor64-Private/working").resolve()):
        raise ValueError("ABBA capture must be private working output")
    for path,pin in ((BANK,BANK_SHA),(EXPECTED,EXPECTED_SHA)):
        if sha256(path)!=pin: raise ValueError("trained bank or T75 SHA mismatch: "+str(path))
    if not VERIFY_ROM.is_file(): raise FileNotFoundError(VERIFY_ROM)
    locks=json.loads((HERE/"ROM_LOCK.json").read_text())
    if locks.get("schema")!="g3-vsum-pair-v1": raise ValueError("unrecognized lock schema")
    builds=[]
    for name,arm in ARMS:
        m=locks["arms"][arm]
        build=HERE/("rom-"+arm)/"g5l2"
        rom=build/"x5v6_g5l2.z64"
        if rom.stat().st_size!=66715648 or m["bytes"]!=66715648 or sha256(rom)!=m["sha256"]:
            raise ValueError("invalid pin/size: "+name)
        manifest=json.loads((build/"manifest.json").read_text())
        if manifest["rom_sha256"]!=m["sha256"] or not manifest["g3_runtime"]["attention_pipeline"]:
            raise ValueError("manifest mismatch: "+name)
        if arm=="on":
            source=json.loads((HERE/"rom-on/vsum-staging.json").read_text())
            if source!=m["staging"] or source["flag"]!="--g3-rsp-vector-vsum":
                raise ValueError("opt-in staging provenance drift")
        if m["overlay"]["text"]>4096 or m["overlay"]["data"]>4096:
            raise ValueError("RSP memory overflow: "+name)
        builds.append((name,build))
    return builds

def parity_gate():
    path=HERE/"ARES_EXACT.json"
    if not path.is_file():
        raise ValueError("HARD BLOCK: no Ares actual RSP-vs-C 128/128 receipt at "+str(path))
    v=json.loads(path.read_text())
    rom=json.loads((HERE/"ROM_LOCK.json").read_text())["arms"]["on"]["sha256"]
    ares=json.loads((HERE/"ares-build-receipt.json").read_text())
    if not (v.get("rom_sha256")==rom and
            v.get("rsp_overlay_executed") is True and
            v.get("headless") is True and v.get("console_touched") is False and
            v.get("reference")=="lever3/vsum_c_reference.c" and
            v.get("cases")==128 and v.get("exact")==128 and
            v.get("heads")==128*20*8 and v.get("elements")==128*20*8*64 and
            v.get("instructions")==128*20*8*8937 and
            v.get("dmas")==128*20*8*18 and
            v.get("output_lines")==128 and v.get("returncode")==0 and
            v.get("fp32_t75_crc_exact")==128 and
            v.get("host_replay_crc_exact")==128 and
            v.get("source_sha256")==sha256(HERE/"vsum_probe_hook.h") and
            v.get("ares_library_sha256")==ares["library_sha256"]):
        raise ValueError("HARD BLOCK: emulator proof does not bind RSP execution and T75")
    return v

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output-root",required=True,type=Path)
    ap.add_argument("--execute",action="store_true",help="hardware owner ONLY")
    args=ap.parse_args()
    out=args.output_root.resolve()
    builds=preflight(out)
    proven=parity_gate()  # Both plan and execute must check before importing SC64.
    for name,build in builds:
        print(f"{name}: {build.relative_to(ROOT)} => {out/name}")
    if not args.execute:
        print(f"PREFLIGHT PASS, HEADLESS ARES {proven['exact']}/128 exact, gate OPEN; SC64 UNTOUCHED")
        return
    # Only the authorized hardware seat may enter the guarded outer session.
    sys.path[:0]=[str(ROOT/"scripts"),str(ROOT/"benchmarks/n64/g3_champ16k_runtime_v1")]
    from sc64_lock import sc64_session
    import run_sustained_physical as runner
    results=[]
    out.mkdir(parents=True,exist_ok=False)
    with sc64_session("b-7bk-lever3-VSUM-ABBA",wait_timeout=3600,
                      hold_timeout=9600,preflight_ping=True,teardown_reboot=True):
        for name,build in builds:
            print(f"START {name} SC64",flush=True)
            params=[str(runner.__file__),"--build",str(build),
                    "--verify-rom",str(VERIFY_ROM),"--bank",str(BANK),
                    "--bank-sha256",BANK_SHA,"--expected",str(EXPECTED),
                    "--output",str(out/name),"--verify-timeout","1200",
                    "--hold-timeout","3600","--wait-timeout","60"]
            previous=sys.argv
            try:
                sys.argv=params
                runner.main()
            finally:
                sys.argv=previous
            row=json.loads((out/name/"result.json").read_text())
            toks=row.get("tokens") or []
            if not row.get("passed") or len(toks)!=128:
                raise RuntimeError("ABBA stop: token/CRC mismatch "+name)
            if row.get("runtime_guard")!="T64BENCH,G3_MEMORY_GUARD,checks=255,heap=ok,stack=ok":
                raise RuntimeError("ABBA stop: guards "+name)
            hz=int(toks[0].get("ticks_per_sec") or
                   (row.get("t75_sampler") or {}).get("ticks_per_sec") or 0)
            if not hz: raise RuntimeError("ABBA stop: no measured tick rate")
            ms=1000*sum(int(t["total_ticks"]) for t in toks)/hz/len(toks)
            results.append({"run":name,"ms_per_token":round(ms,6),
                            "rom_sha256":sha256(build/"x5v6_g5l2.z64"),
                            "token_count":128,"full_crc_exact":True,"guards":255})
            print(name,"ms/token",ms,flush=True)
        (out/"ABBA_SUMMARY.json").write_text(json.dumps({
            "order":"A1,B1,B2,A2","guarded":True,"runs":results},indent=2)+"\n")
    print("ABBA complete, console parked:",out)

if __name__=="__main__":
    main()
