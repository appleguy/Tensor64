#!/usr/bin/env python3
"""Headless Ares vs exact signed-int32 C oracle on trained SFT-A T75 heads.

Generates shadow C only inside lever3, never alters production or third-party
source. Executes ValueDot_Run compiled in the *pinned opt-in ROM*, with real
weights and V data from the original CPU host autoregressive sampler, and
checks all 64 intermediate output channels per head plus final T75 logit CRC.
The Ares bridge executes RSP IPU/VU instructions and emulates only SP DMAs.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
BUILD=HERE/"rom-on/g5l2"
SRC=BUILD/"source/benchmarks/n64/e2e_decoder_v1"
OBJCOPY=Path("/Users/tech/.local/share/n64-toolchain/bin/mips64-elf-objcopy")
NM=Path("/Users/tech/.local/share/n64-toolchain/bin/mips64-elf-nm")
PRIVATE=Path("/Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom")
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def run(cmd, **kwargs):subprocess.run(cmd,check=True,**kwargs)

def prepare():
    pins=json.loads((HERE/"ROM_LOCK.json").read_text())
    rom=BUILD/"x5v6_g5l2.z64"
    if sha(rom)!=pins["arms"]["on"]["sha256"]:raise RuntimeError("opt-in ROM SHA drift")
    shadow=HERE/"shadow"
    shadow.mkdir(exist_ok=True)
    source=(SRC/"host_engram_replay.c").read_text()
    edits=(
      ('#include "host_binding.h"','#include "host_binding.h"\n#include "vsum_probe_hook.h"'),
      ('e_backend be = e_cpu_backend; be.prepare_layer = replay_prepare_layer;',
       'e_backend be = e_cpu_backend; be.prepare_layer = replay_prepare_layer;\n'
       '    if (!g3_probe_setup()) return 14; be.value_dots = g3_probe_val;'),
      ('    if (s.pos != 255) return 11;','    if (s.pos != 255) return 11;\n'
       '    if (!g3_probe_finalize()) return 15;'))
    for a,b in edits:
        assert source.count(a)==1,(a,source.count(a))
        source=source.replace(a,b,1)
    (shadow/"host_engram_replay.c").write_text(source)
    elf=BUILD/"build/obj/rsp_attention_kv.elf"
    sym=NM.as_posix()
    lines=subprocess.check_output([sym,"-n",str(elf)],text=True)
    matches=re.findall(r"(?m)^([0-9a-fA-F]{8})\s+\w\s+ValueDot_Run$",lines)
    assert len(matches)==1
    addr=int(matches[0],16)-0xa4001000
    if addr!=0x6dc:raise RuntimeError("RSP ValueDot entry changed: "+hex(addr))
    for section,name in ((".text","vsum-imem.bin"),(".data","vsum-dmem.bin")):
        run([str(OBJCOPY),"--only-section="+section,"-O","binary",str(elf),str(shadow/name)])
    text=shadow/"vsum-imem.bin";data=shadow/"vsum-dmem.bin"
    if (text.stat().st_size,data.stat().st_size)!=(2336,3632):
        raise RuntimeError("RSP IMEM/DMEM size changed")
    return shadow,text,data

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke",action="store_true",help="one real T75 token, not the ABBA parity gate")
    a=p.parse_args()
    shadow,text,data=prepare()
    if not (HERE/"libares_vsum.dylib").is_file():run(["python3",str(HERE/"build_ares_vsum.py")])
    flags=["-O2","-std=c11","-fno-fast-math","-ffp-contract=off",
           "-DE_F_CFG=704","-DE_LOOPS_CFG=4","-DX5V6_G=5","-DX5V6_R=2",
           "-DX5V6_MOE_E=10","-DX5V6_MOE_EXPERT=640","-DX5V6_MOE_ROUTER_GEMV=1",
           "-DX5V6_A2=1","-DX5V6_VOCAB=16384","-DX5V6_CTX=256"]
    binary=shadow/"host-t75-ares-vsum"
    cc=["cc",*flags,"-I"+str(SRC),"-I"+str(HERE),str(shadow/"host_engram_replay.c"),
        str(SRC/"e2e_core.c"),str(HERE/"libares_vsum.dylib"),
        "-Wl,-rpath,"+str(HERE),"-lm","-o",str(binary)]
    run(cc)
    cmd=[str(binary),str(BUILD/"oracle/weights_full.bin"),str(BUILD/"oracle/prompts.bin"),
         str(BUILD/"engram_kv_fused.bin"),str(BUILD/"engram_norms.bin"),
         str(PRIVATE/"exp-e1/sol11_bank.bin"),str(BUILD/"oracle/moe_experts.bin")]
    env=dict(os.environ,T64_G3_ASSETS=str(BUILD/"build/obj/fsroot"),
             T64_VSUM_TEXT=str(text),T64_VSUM_DMEM=str(data))
    if a.smoke:env["T64_VSUM_SMOKE"]="1"
    name="smoke" if a.smoke else "full"
    with (HERE/(name+"-ares-t75.txt")).open("w") as stdout, (HERE/(name+"-ares.log")).open("w") as stderr:
        res=subprocess.run(cmd,stdout=stdout,stderr=stderr,env=env)
    output=(HERE/(name+"-ares-t75.txt")).read_text().splitlines()
    baseline=(HERE/"host-on-t75.txt").read_text().splitlines()
    reference=(PRIVATE/"expected-t75.txt").read_text().splitlines()
    notes=(HERE/(name+"-ares.log")).read_text()
    match=re.search(r"G3_VSUM_ARES_PASS tokens=(\d+) heads=(\d+) elements=(\d+) instructions=(\d+) dmas=(\d+) fnv=([0-9a-f]+)",notes)
    receipt=dict(schema="g3-vsum-ares-real-t75-v1",rom_sha256=sha(BUILD/"x5v6_g5l2.z64"),
       rsp_overlay_executed=bool(match),reference="lever3/vsum_c_reference.c",
       ares_library_sha256=sha(HERE/"libares_vsum.dylib"),rsp_text_sha256=sha(text),
       rsp_dmem_sha256=sha(data),cases=int(match[1]) if match else 0,
       exact=int(match[1]) if match else 0,
       heads=int(match[2]) if match else 0,elements=int(match[3]) if match else 0,
       instructions=int(match[4]) if match else 0,dmas=int(match[5]) if match else 0,
       element_fnv=match[6] if match else None,fp32_t75_crc_exact=sum(x==y for x,y in zip(output,reference)),
       reference_lines=len(reference),host_replay_crc_exact=sum(x==y for x,y in zip(output,baseline)),
       output_lines=len(output),returncode=res.returncode,
       headless=True,console_touched=False,source_sha256=sha(HERE/"vsum_probe_hook.h"),
       command=["python3","codesign/binding_chain_750/lever3/run_ares_vsum.py"]+
                 (["--smoke"] if a.smoke else []))
    out=HERE/("ARES_SMOKE.json" if a.smoke else "ARES_EXACT.json")
    if not a.smoke and not (res.returncode==0 and match and int(match[1])==128 and
                           receipt["heads"]==128*20*8 and receipt["elements"]==128*20*8*64 and
                           receipt["fp32_t75_crc_exact"]==128 and len(output)==128):
        (HERE/"ARES_FAILED.json").write_text(json.dumps(receipt,indent=2)+"\n")
        print("FAIL: Ares parity not proven; see ARES_FAILED.json and full-ares.log",receipt)
        raise SystemExit(1)
    out.write_text(json.dumps(receipt,indent=2,sort_keys=True)+"\n")
    print(json.dumps(receipt,sort_keys=True,indent=2))
    if res.returncode or not match or receipt["fp32_t75_crc_exact"]!=128:
        raise SystemExit(1)
if __name__=="__main__":main()
