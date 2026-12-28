"""Stream the original HRP kernels and HAF tail into an isolated sweep."""
import importlib.util
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
N64=HERE.parent
spec=importlib.util.spec_from_file_location("hra",N64/"haidass_pair_active/generate.py")
hra=importlib.util.module_from_spec(spec)
spec.loader.exec_module(hra)
hrp=hra.hrp
part,once=hra.part,hra.once
IMAGES=("pd","prep","pair","mb")


def render(name):
    if name=="mb":return hrp.hpn.hpr.hap.haf.program(name)
    if name in IMAGES:return hrp.render(name)
    if name.startswith("sdk/"):return hra.render(name).replace("HRA,IMAGE,","HGS,IMAGE,")
    if name=="rules":
        mk=hra.render(name).replace("pd pair"," ".join(IMAGES))
        return mk.replace("haidass_pair_active","haidass_gate_sweep").replace("T64 Haidass PI pair","T64 Haidass gate")
    if name=="embed":
        return ".section .rodata\n"+"".join(
            f'.balign 16\n.globl {t}_start,{t}_end\n{t}_start:\n.incbin "obj/{t}.bin"\n{t}_end:\n'
            for t in IMAGES)
    if name not in ("host","guest"):raise ValueError(name)
    raw=hrp.render(name).replace("HRP,","HGS,")
    layout=(HERE/"sweep.h").read_text()
    if name=="host":
        front=raw[:raw.index("static int check_wide(")]
        return hra.position(front)+(hra.HRP/"layout.h").read_text()+layout+(HERE/"host.c").read_text()
    front=hra.position(raw[:raw.index('/* Every case starts')])
    front=once(front,"pair_start[],pair_end[];","pair_start[],pair_end[],mb_start[],mb_end[];")
    front=once(front,"{pair_start,pair_end}","{pair_start,pair_end},{mb_start,mb_end}")
    front=once(front,"PhysicalAddr(lease)>LOW","PhysicalAddr(lease)>ROW0")
    front=once(front,"vi>LOW-320u","vi>ROW0-320u")
    source=(hra.HRP/"guest.c").read_text()
    four=part(source,"/* Same uncached","void launch(command")
    four=four[:four.rindex("static __attribute__")]
    ingress=part((N64/"haidass_qkv_reuse/guest.c").read_text(),
                  "static __attribute__((noinline,noclone))\nvoid ingress","static void measure(")
    ingress=once(ingress,"ingress(observation","ingress(serial_stamp")
    runtime=(N64/"haidass_pair_active/guest.c").read_text()
    joint=part(runtime,"/* Common joint poll.","static void measure(")
    joint=once(joint,"void bracket(observation *o,const location *q,bool eight,bool active)",
               "void bracket(observation *o,unsigned slab_index,bool eight)")
    joint=once(joint,"unsigned n=eight?1u:2u;",
               "unsigned n=eight?1u:2u;\n    unsigned piece=neighbor[slab_index];\n"
               "    bool active=piece!=CUTS;\n    const cut *q=pieces+(active?piece:0);\n"
               "    unsigned image_index=slab_index==14?3:(eight?2:0);")
    joint=joint.replace("images[eight]","images[image_index]").replace("lengths[eight]","lengths[image_index]")
    joint=once(joint,"q->cart","q->rom")
    joint=once(joint,"desc[eight?2:j]","desc[slab_index][j]")
    driver=(HERE/"guest.c").read_text()
    return front+layout+once(driver,'#include "brackets.inc"',four+ingress+joint)


if __name__=="__main__":sys.stdout.write(render(sys.argv[1]))

# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.147
