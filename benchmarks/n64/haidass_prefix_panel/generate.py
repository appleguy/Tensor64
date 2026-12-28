"""Four variants of the pinned HPR wide loop, streamed directly to the SDK."""
from pathlib import Path
import importlib.util
import subprocess
import sys

HERE=Path(__file__).resolve().parent
HPR=HERE.parent/"haidass_prefix_row"
PIN="a811c762af9d154817afef8fc0ae77c8a356bbf5"
ORDER="aAbBcCdDabdcABDCBCADbcadcdbaCDBADACBdacb"
IMAGES=("pa","pb","pc","pd")

for f in ("generate.py","guest.c","payload.h","host.c"):
    raw=subprocess.check_output(["git","cat-file","blob",f"{PIN}:benchmarks/n64/haidass_prefix_row/{f}"],cwd=HERE)
    if raw!=(HPR/f).read_bytes():raise ValueError("HPR changed: "+f)
spec=importlib.util.spec_from_file_location("hpr",HPR/"generate.py")
hpr=importlib.util.module_from_spec(spec)
spec.loader.exec_module(hpr)
once,part=hpr.once,hpr.part


def program(which):
    text=hpr.render("wb")
    old=text.split("hac_inner:\n")[1]
    if which&1:
        text=once(text,part(text,"    sll t2,s5,7\n","    sll t1,s5,6\n"),
                  "    sll t2,s5,9\n    addu t2,t2,s1\n    dma_read t1,t2,511\n    dma_wait\n")
    if which&2:
        text=once(text,part(text,"    ori t3,zero,8\nstart_bank:","    move s5,zero\ngroup:"),
                  "    dma_read t1,t2,1023\n    dma_wait\n")
    if text.split("hac_inner:\n")[1]!=old:raise ValueError("changed inner loop")
    return text


def render(name):
    if name in IMAGES:return program(IMAGES.index(name))
    if name=="embed":
        return ".section .rodata\n"+"".join(
            f'.balign 16\n.globl {tag}_start,{tag}_end\n{tag}_start:\n.incbin "obj/{tag}.bin"\n{tag}_end:\n'
            for tag in IMAGES)
    if name=="rules":
        code=hpr.render(name).replace("wb"," ".join(IMAGES))
        return code.replace("haidass_prefix_row","haidass_prefix_panel").replace("T64 Haidass row","T64 Haidass panels")
    if name.startswith("sdk/"):return hpr.render(name).replace("HPR,","HPN,")
    panel=(HERE/"panel.h").read_text()
    if name=="host":
        code=hpr.render("host").replace("HPR,","HPN,")
        return once(code,"int main(void)","static int prepare_host(void)")+once(
            (HERE/"host.c").read_text(),'#include "panel.h"',panel)
    if name!="guest":raise ValueError(name)
    base=hpr.render("guest").replace("HPR,","HPN,")
    env=base[:base.index("static bool concurrent(")]
    env=once(env,"CASES=20","CASES=40")
    env=once(env,"aAbBaABbAbaBbBAaBabA",ORDER)
    env=once(env,"wb_start[],wb_end[]",",".join(f"{t}_start[],{t}_end[]" for t in IMAGES))
    env=once(env,"{wb_start,wb_end}",",".join("{"+t+"_start,"+t+"_end}" for t in IMAGES))
    env=once(env,"bool restored;","unsigned pack0,pack1,panel_bad;\n    bool restored;")
    bracket=part(base,"/* Preserve the HAP stamp","static void measure(")
    report=part(base,"static void report(","int main(void)")
    report=once(report,"imem=%u,setup=","imem=%u,requests=%u,setup=")
    report=once(report,"candidate(i)?'b':'a',active,i<4,o->bytes,",
                "'a'+path_id(i),active,i<8,o->bytes,descriptor_count(path_id(i)),")
    mark='    debugf("HPN,CHECK,'
    report=once(report,mark,"    report_panel(i,o);\n"+mark)
    code=once((HERE/"guest.c").read_text(),'#include "panel.h"',panel)
    for key,source in (("runtime",env),("bracket",bracket),("report",report)):
        code=once(code,f'#include "hpn_{key}.inc"',source)
    return code


if __name__=="__main__":sys.stdout.write(render(sys.argv[1]))

# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.92
