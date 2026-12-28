"""Offline Mac host, libdragon and Ares paths for synthetic native Q4_K."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
REF = "e67a1307a3dd2cbfee856471a8c4acf5bedbedae"
BUILD = "/Volumes/NVM/T64-build/tinybrain-affine-native-20261228"
ROM = "tinybrain_affine_native.z64"
SDK = "/Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain"
EMBED = """
.section .rodata
.balign 16
.globl program_begin,program_end
program_begin: .incbin "obj/native.bin"
program_end:
"""


def blob(file):
    return subprocess.check_output(["git","show",f"{REF}:benchmarks/n64/{file}"],
                                   cwd=HERE,text=True)


def part(text, first, last):
    return text[text.index(first):text.index(last)]


def program(unit):
    tb=blob("tinybrain/tinybrain.c")
    affine=blob("tinybrain/v8_affine.h").replace('#include "v8_blocks.h"',
                                                blob("tinybrain/v8_blocks.h"))
    fixture=(HERE/"fixture.h").read_text().replace('#include "v8_affine.h"',affine)
    return ("#include <stdint.h>\n#include <string.h>\n"+
            part(tb,"static float from_bits(","static uint32_t bits_of(")+
            part(tb,"static float from_half(","/* Round to nearest,")+
            part(tb,"static inline float scale_of(","#ifdef TB_V8\n#include \"v8_blocks.h\"")+
            (HERE/unit).read_text().replace('#include "fixture.h"',fixture))


def mac(*args, data=None):
    return subprocess.run(["fleet-ssh","-C",BUILD,"mac.local",*args],
                          input=data,text=True,check=True)


def make(target,data=None):
    mac("bash","-ec",
        'export TMPDIR="$PWD/obj"; export PATH="$2/bin:$PATH"; '
        'make -f <(printf "%s\n" "$1") "N64_INST=$2" "$3"',
        "affine", (HERE/"Makefile").read_text(),SDK,target,data=data)


def ares():
    source=blob("v6_k3_stripe/ares.sh")
    source=(source.replace("/Volumes/NVM/T64-build/v6-k3-stripe-20261228",BUILD)
            .replace("v6_k3_stripe","tinybrain_affine_native")
            .replace("V6KV,END,mode=fallback,cases=12,errors=0,restored=1",
                     "TBAQ,END,cases=24,bad=0")
            .replace("V6KV,END,","TBAQ,END,").replace("V6KV,FAIL,","TBAQ,FAIL,"))
    subprocess.run(["bash","-ec",source],check=True)


if __name__=="__main__":
    mode=sys.argv[1]
    if mode=="ares":
        ares()
    elif mode in ("host","build"):
        subprocess.run(["fleet-ssh","-C","/Volumes/NVM/T64-build","mac.local",
                        "mkdir","-p",BUILD+"/obj"],check=True)
        if mode=="host":
            make("host",program("host.c"))
        else:
            make("native",(HERE/"native.S").read_text())
            make("embed",EMBED)
            make("guest",program("guest.c"))
            make(ROM)
    else:
        raise ValueError(mode)
