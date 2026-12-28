"""Compose the pinned HPN C/D and HAF M, without changing any RSP words."""
import importlib.util
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
HPN=HERE.parent/"haidass_prefix_panel"
PIN="dc1473d1f68cb5b2d3a4c10c30d125d7d445b6ae"
IMAGES=("pc","pd","mb")
for name in ("generate.py","guest.c","panel.h"):
    obj=f"{PIN}:benchmarks/n64/haidass_prefix_panel/{name}"
    if subprocess.check_output(["git","cat-file","blob",obj],cwd=HERE)!=(HPN/name).read_bytes():
        raise ValueError("changed HPN source: "+name)
spec=importlib.util.spec_from_file_location("hpn",HPN/"generate.py")
hpn=importlib.util.module_from_spec(spec)
spec.loader.exec_module(hpn)
haf=hpn.hpr.hap.haf
once,part=hpn.once,hpn.part


def fixture(text):
    # Advance the signed weight/scale oracle by global output row.
    text=once(text,"static int weight(unsigned r,unsigned c)\n{",
              "static unsigned first_row;\nstatic int weight(unsigned r,unsigned c)\n{\n    r+=first_row;")
    text=once(text,"scales[(strip+group*3+quarter)&7]","scales[(strip+first_row/32+group*3+quarter)&7]")
    return text


def render(name):
    if name in IMAGES:
        return haf.program(name) if name=="mb" else hpn.render(name)
    if name.startswith("sdk/"):
        return hpn.render(name).replace("HPN,IMAGE,","HQR,IMAGE,")
    if name=="embed":
        return ".section .rodata\n"+"".join(
            f'.balign 16\n.globl {tag}_start,{tag}_end\n{tag}_start:\n.incbin "obj/{tag}.bin"\n{tag}_end:\n'
            for tag in IMAGES)
    if name=="rules":
        mk=hpn.render(name).replace("pa pb pc pd"," ".join(IMAGES))
        return mk.replace("haidass_prefix_panel","haidass_qkv_reuse").replace("T64 Haidass panels","T64 Haidass QKV")
    matrix=(HERE/"matrix.h").read_text()
    if name=="host":
        host=hpn.render(name)
        base=fixture(host[:host.index("static unsigned be(")])
        oracle=part(host,"static unsigned be(","static int check_wide(")
        return base+matrix+oracle+(HERE/"host.c").read_text()
    if name!="guest":raise ValueError(name)
    g=hpn.render("guest").replace("HPN,","HQR,")
    prefix=fixture(g[:g.index("/* Physical offsets from .79")])
    after_map=g.index("/* sample_span",g.index("static inline uint8_t sample_byte"))
    support=g[after_map:g.index("extern const uint8_t pa_start[]")]
    env=part(g,"extern const uint8_t pa_start[]","static unsigned base_act(")
    env=once(env,"pa_start[],pa_end[],pb_start[],pb_end[],pc_start[],pc_end[],pd_start[],pd_end[]",
             ",".join(f"{t}_start[],{t}_end[]" for t in IMAGES))
    env=once(env,"{pa_start,pa_end},{pb_start,pb_end},{pc_start,pc_end},{pd_start,pd_end}",
             ",".join("{"+t+"_start,"+t+"_end}" for t in IMAGES))
    env=once(env,part(env,"/* One warmup","_Static_assert(sizeof sequence"),'static const char sequence[]="CDCDDCCDDCCDDC";\n')
    env=once(env,"static observation samples[CASES];","")
    pack=part(g,"/* This is a deliberately visible","/* Preserve the HAP stamp")
    bracket=part(g,"/* Preserve the HAP stamp","static void measure(")
    bracket=once(bracket,"*image,bool active)\n{","*image,const uint8_t *header,const cut *read)\n"
                 "{\n    bool active=read!=NULL;")
    bracket=once(bracket,"*PI_DRAM_ADDR=NEXT;\n    *PI_CART_ADDR=CART;",
                 "if(active){*PI_DRAM_ADDR=read->dest;*PI_CART_ADDR=0x10000000u+read->rom;}")
    bracket=once(bracket,"*PI_WR_LEN=PI_BYTES-1;","*PI_WR_LEN=read->bytes-1;")
    bracket=once(bracket,"dmem+HEADER","header+HEADER")
    return prefix+matrix+support+env+pack+bracket+(HERE/"guest.c").read_text()


if __name__=="__main__":sys.stdout.write(render(sys.argv[1]))

# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.102
