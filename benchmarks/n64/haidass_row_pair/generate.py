"""Stream an HPN control, the tested .111 inner and the HRP controller."""
import importlib.util
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
HPN=HERE.parent/"haidass_prefix_panel"
PIN="dc1473d1f68cb5b2d3a4c10c30d125d7d445b6ae"
for name in ("generate.py","guest.c","panel.h"):
    expected=subprocess.check_output(["git","cat-file","blob",f"{PIN}:benchmarks/n64/haidass_prefix_panel/{name}"],cwd=HERE)
    if expected!=(HPN/name).read_bytes():
        raise ValueError(f"HPN changed: {name}")
spec=importlib.util.spec_from_file_location("hpn",HPN/"generate.py")
hpn=importlib.util.module_from_spec(spec)
spec.loader.exec_module(hpn)
once,part=hpn.once,hpn.part
IMAGES=("pd","prep","pair")

# The startup label and DMA macros apply only to the two new images.
PRELUDE=r"""
#include <rsp.inc>
.set noreorder
.set noat
.text
.balign 8
.globl hrp_entry
.macro dma_wait
1:
    mfc0 t0,$4
    andi t0,t0,12
    bnez t0,1b
    nop
.endm
.macro dma local, dram, size, dir
    mtc0 \local,$0
    mtc0 \dram,$1
    ori t0,zero,\size
    .if \dir == 2
    mtc0 t0,$2
    .else
    mtc0 t0,$3
    .endif
.endm
hrp_entry:
"""


def tile(ins,base,reg,element,offset):
    # The controller holds both addresses in t2 and t3. LTV rotates
    # the destination register. Rotated SQV restores natural lane order.
    assert 0<=offset<=1008 and offset%16==element%2==0
    op,sub=(0x32,11) if ins=="ltv" else (0x3a,4)
    w=op<<26|base<<21|reg<<16|sub<<11|element<<7|offset//16
    return f"    .word 0x{w:08x} /* {ins} v{reg}, {element}, {offset}(r{base}) */"


def turn(src,dst,inc,out,second=False,weights=False):
    group=range(2) if second else range(1)
    # In-place weights must finish BOTH reads before writing either tile.
    return [tile("ltv",10,8*h,(-2*q)&15,src+inc*q+128*h) for h in group for q in range(8)]+[
        tile("sqv",10 if weights else 11,j+8*h,2*j,dst+out*j+16*h)
        for h in group for j in range(8)]


def transform(kind):
    lines=[]
    if kind=="weights":
        for pos in (0,256):
            lines+=turn(pos,pos,16,32,True,True)
    elif kind=="pack":
        for i in range(8):
            lines+=turn(16*i,128*i,128,16)
    elif kind=="drain":
        for i in range(4):
            for half in (0,16):
                lines+=turn(256*i+half,32*i+half,32,128)
    else:raise ValueError(kind)
    return "\n".join(lines)


def inner():
    emit=hpn.hpr.hap.haf.emit
    commands=emit.CONTROL.parents[3]/"staged-20261228/panels/reuse/commands"
    sys.path[:0]=[str(commands),str(emit.REPO)]
    import rowkernel
    _,words,_=rowkernel.emit(0)
    assert words[-1]==13 and len(words)==194
    return "\n".join(f"    .word 0x{w:08x}" for w in words[:-1])


def program(name):
    if name=="pd":return hpn.render("pd")
    code=PRELUDE+(HERE/(name+".S")).read_text()
    if name=="prep":return once(code,'#include "pack.inc"',transform("pack"))
    assert code.count('#include "weights.inc"')==2
    code=code.replace('#include "weights.inc"',transform("weights"))
    code=once(code,'#include "drain.inc"',transform("drain"))
    return once(code,'#include "inner.inc"',inner())


def fixture(code):
    code=once(code,"ROWS=4","ROWS=8")
    code=once(code,"{'w',7,8,6962928,7494640}","{'w',7,8,6979440,7494640}")
    return once(code,"(c+19)*0x06c7cbd5u","(c+19+977*(p-3))*0x06c7cbd5u")


def render(name):
    if name in IMAGES:return program(name)
    if name.startswith("sdk/"):return hpn.render(name).replace("HPN,IMAGE,","HRP,IMAGE,")
    if name=="embed":
        blocks=[f'.balign 16\n.globl {i}_start,{i}_end\n{i}_start:\n.incbin "obj/{i}.bin"\n{i}_end:\n'
                for i in IMAGES]
        return ".section .rodata\n"+"".join(blocks)
    if name=="rules":
        mk=hpn.render("rules").replace("pa pb pc pd"," ".join(IMAGES))
        mk=once(mk," --align 524288 obj/carrier.bin","")
        mk=once(mk,"zhash $@ obj/carrier.bin","zhash $@")
        return mk.replace("haidass_prefix_panel","haidass_row_pair").replace("T64 Haidass panels","T64 Haidass pair")
    if name not in ("host","guest"):raise ValueError(name)
    raw=hpn.render(name).replace("HPN,","HRP,")
    shared=fixture(raw[:raw.index("/* Physical offsets from .79")])
    layout=(HERE/"layout.h").read_text()
    if name=="host":
        shared=once(shared,"sp_bytes=%u,requests=%u","control_bytes=%u,control_requests=%u")
        shared=once(shared,"sp_bytes(g),requests(g)","2*sp_bytes(g),2*(requests(g)-217)")
        return shared+layout+(HERE/"host.c").read_text()
    support=part(raw,'#line 1 "crash_recovery.h"',"extern const uint8_t pa_start[]")
    definitions=part(raw,"typedef struct {const uint8_t *start", "/* One warmup")
    definitions=once(definitions,"{pa_start,pa_end},{pb_start,pb_end},{pc_start,pc_end},{pd_start,pd_end}",
                     ",".join("{"+i+"_start,"+i+"_end}" for i in IMAGES))
    extern="extern const uint8_t "+",".join(f"{i}_start[],{i}_end[]" for i in IMAGES)+";\n"
    runtime=part(raw,"static pipe_profile profile;","static unsigned base_act(")
    return shared+layout+support+extern+definitions+runtime+(HERE/"guest.c").read_text()


if __name__=="__main__":sys.stdout.write(render(sys.argv[1]))

# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.116
