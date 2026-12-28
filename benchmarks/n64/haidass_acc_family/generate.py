"""Stream the three held geometries using the pinned HAC controller and inner words."""
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
HAC = HERE.parent/"haidass_acc"
PIN = "fa5a750c67612540f57aa686913126621de973ab"
SHAPES = {"w":(7,8),"m":(6,8),"l":(2,26)}
NAMES = tuple(s+a for s in SHAPES for a in "ab")


def original(name):
    pinned = subprocess.check_output(["git","cat-file","blob",
        f"{PIN}:benchmarks/n64/haidass_acc/{name}"],cwd=HERE)
    if (HAC/name).read_bytes()!=pinned:
        raise ValueError(f"{name} differs from HAC")
    return pinned.decode()


original("emit.py")
sys.path.insert(0,str(HAC))
import emit


def once(src,old,new):
    if src.count(old)!=1:
        raise ValueError(old)
    return src.replace(old,new)


def part(src,start,end):
    first=src.index(start)
    return src[first:src.index(end,first)]


def program(tag):
    strips,groups=SHAPES[tag[0]]
    size=strips*groups*1024
    text=original("rsp_command.S")
    edits=[
        ("dma_read t1,t2,31",f"dma_read t1,t2,{groups*4-1}"),
        ("addiu t2,t2,16384",f"ori t0,zero,{size}\n    addu t2,t2,t0"),
        ("addiu t3,s5,-7",f"addiu t3,s5,-{groups-1}"),
        ("addiu t2,s7,2048",f"addiu t2,s7,{strips*1024}"),
        ("addiu t0,s5,-8",f"addiu t0,s5,-{groups}"),
        ("addiu s7,s7,2048",f"addiu s7,s7,{strips*1024}"),
        ("addiu t0,s4,-2",f"addiu t0,s4,-{strips}"),
    ]
    if strips!=2:
        # 7*8=64-8 or 6*8=64-16. Scales are 8 bytes per strip per group.
        shift={7:3,6:4}[strips]
        edits.append(("sll t1,s5,4",f"sll t1,s5,6\n    sll t2,s5,{shift}\n    subu t1,t1,t2"))
    for old,new in edits:
        text=once(text,old,new)
    words=emit.core({"a":"control","b":"peeled"}[tag[1]])
    return text+"\n"+"".join(f"    .word 0x{w:08x}\n" for w in words)+"    jr ra\n    nop\n    .balign 8\n"


def rules():
    s=original("Makefile")
    s=s.replace("control peeled"," ".join(NAMES)).replace("haidass_acc","haidass_acc_family")
    s=once(s,"T64 Haidass ACC","T64 Haidass Family")
    s=once(s," --align 524288 obj/carrier.bin","")
    s=once(s,"zhash $@ obj/carrier.bin","zhash $@")
    s=once(s,"bash build.sh",'@echo "Use bash build.sh from Studio"')
    return s


def generate(name):
    if name in NAMES:
        return program(name)
    if name=="rules":
        return rules()
    if name=="embed":
        return ".section .rodata\n"+"".join(
            f'.balign 16\n.globl {tag}_start,{tag}_end\n{tag}_start:\n.incbin "obj/{tag}.bin"\n{tag}_end:\n'
            for tag in NAMES)
    if name.startswith("sdk/"):
        return emit.sdk(name)
    if name not in ("host","guest"):
        raise ValueError(name)
    donor=original("guest.c")
    parts={
        "fixture.h":(HERE/"fixture.h").read_text(),
        "synthetic.inc":part(original("fixture.h"),"static void put16","static void make_fixture"),
        "count.inc":part(donor,"static inline unsigned count_read","#define REPORT"),
        "io.inc":part(donor,"static unsigned diff","static void prepare"),
        "upload.inc":part(donor,"static inline void wait_dma","static __attribute__((noinline,noclone)) void transfer"),
        "execute.inc":part(donor,"static __attribute__((noinline,noclone)) void execute_command","static void inspect("),
    }
    def expand(match):
        key=match.group(1)
        return include(parts[key]) if key in parts else emit.sdk(key)
    def include(s):
        return re.sub('^#include "([^"]+)"$',expand,s,flags=re.M)
    return include((HERE/(name+".c")).read_text())


if __name__=="__main__":
    sys.stdout.write(generate(sys.argv[1]))

# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.67
