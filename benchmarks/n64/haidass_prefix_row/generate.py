"""Compose a separate row-placement fixture around the exact HAP controller.

Render tools, helpers and inputs in memory. No firmware checkout or staging.
"""
import importlib.util
from pathlib import Path
import subprocess
import sys

HERE=Path(__file__).resolve().parent
HAP=HERE.parent/"haidass_acc_active"
PIN="16fbde0040aa11a45118d8ee66aad65df71af5f1"


def pinned(name):
    raw=subprocess.check_output(["git","cat-file","blob",f"{PIN}:benchmarks/n64/haidass_acc_active/{name}"],cwd=HERE)
    if raw!=(HAP/name).read_bytes():raise ValueError("HAP source changed: "+name)
    return raw.decode()


for source in ("generate.py","guest.c","payload.h"):pinned(source)
spec=importlib.util.spec_from_file_location("hap",HAP/"generate.py")
hap=importlib.util.module_from_spec(spec)
spec.loader.exec_module(hap)
once,part=hap.once,hap.part


def render(name):
    if name=="rules":
        s=hap.generate(name).replace("wa wb","wb")
        return s.replace("haidass_acc_active","haidass_prefix_row").replace("T64 ACC active PI","T64 Haidass row")
    if name=="wb":return hap.generate("wb")
    if name=="embed":return '.section .rodata\n.balign 16\n.globl wb_start,wb_end\nwb_start:\n.incbin "obj/wb.bin"\nwb_end:\n'
    if name.startswith("sdk/"):return hap.sdk(name).replace("HAP,IMAGE,","HPR,IMAGE,")
    payload=(HERE/"payload.h").read_text()
    if name=="host":
        # Reuse the independent packed-nibble comparison with the signed oracle.
        host=hap.generate("host").split(pinned("payload.h"),1)[0]
        if "static int check_wide(" not in host or "int main(void)" in host:raise ValueError("host")
        return host.replace("HAP,HOST","HPR,HOST")+once((HERE/"host.c").read_text(),'#include "payload.h"',payload)
    if name!="guest":raise ValueError(name)
    ref=hap.generate("guest").replace("HAP,","HPR,")
    env=ref[:ref.index("static void prepare(")]
    env=once(env,pinned("payload.h"),payload)
    env=once(env,"LOW=6962928-GUARD, HIGH=7511392+256+PITCH*3+GUARD","LOW=4287024, HIGH=7488240+4*PITCH")
    env=once(env,"wa_start[],wa_end[],wb_start[]","wb_start[]")
    env=once(env,"{wa_start,wa_end},{wb_start,wb_end}","{wb_start,wb_end}")
    env=once(env,"bool restored;","unsigned samples,pi_busy,sp_live,dma_busy,dma_full,pi_sp,pi_dma;\n    bool restored;")
    env=env.replace("the adjacent transfer","the page-ending transfer")
    prepare=part(ref,"static void prepare(","/* Wall is first address")
    prepare=prepare.replace("ACT0","base_act(g)").replace("sum0(g)","base_sum(g)")
    prepare=once(prepare,"seed(NEXT,NULL,BYTES+GUARD);","seed(CURRENT+BYTES,NULL,BYTES+PI_BYTES+GUARD);")
    prepare=once(prepare,"diff(NEXT+BYTES,NULL,GUARD)","diff(CURRENT+BYTES,NULL,BYTES)+diff(NEXT+PI_BYTES,NULL,GUARD)")
    report=part(ref,"static void report(","int main(void)")
    report=once(report,"active?BYTES-1:0","active?PI_BYTES-1:0")
    check='    debugf("HPR,CHECK,'
    report=once(report,check,
        '    debugf("HPR,POLL,id=%u,samples=%u,pi_busy=%u,sp_live=%u,dma_busy=%u,dma_full=%u,pi_sp=%u,pi_dma=%u\\n",\n'
        '           i,o->samples,o->pi_busy,o->sp_live,o->dma_busy,o->dma_full,o->pi_sp,o->pi_dma);\n'+check)
    body=(HERE/"guest.c").read_text()
    for tag,s in (("runtime",env),("prepare",prepare),("report",report)):
        body=once(body,f'#include "hpr_{tag}.inc"',s)
    return body


if __name__=="__main__":sys.stdout.write(render(sys.argv[1]))

# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.89
