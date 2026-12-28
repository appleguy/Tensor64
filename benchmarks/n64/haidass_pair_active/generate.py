"""Build HRA with the HRP images unchanged and two phase-matched ROM reads."""
from pathlib import Path
import importlib.util
import subprocess
import sys

HERE=Path(__file__).resolve().parent
HRP=HERE.parent/"haidass_row_pair"
PIN="4dd795990ef5ba0044b0b4f5f1802e95e560b0ea"
for file in ("generate.py","layout.h","guest.c","host.c","pair.S"):
    expected=subprocess.check_output(["git","cat-file","blob",
                   f"{PIN}:benchmarks/n64/haidass_row_pair/{file}"],cwd=HERE)
    if (HRP/file).read_bytes()!=expected:raise ValueError(f"HRP changed: {file}")
spec=importlib.util.spec_from_file_location("hrp",HRP/"generate.py")
hrp=importlib.util.module_from_spec(spec)
spec.loader.exec_module(hrp)
part,once=hrp.part,hrp.once


def position(text):
    # Select the right 224 global output rows without changing the integer
    # reference, K-major wire layout, quarter scales or activation values.
    text=once(text,"static int weight(unsigned r,unsigned c)\n{",
              "static unsigned first_row;\nstatic int weight(unsigned r,unsigned c)\n{\n    r+=first_row;")
    return once(text,"scales[(strip+group*3+quarter)&7]","scales[(strip+first_row/32+group*3+quarter)&7]")


def render(name):
    if name in ("pd","pair"):return hrp.render(name)
    if name.startswith("sdk/"):return hrp.render(name).replace("HRP,IMAGE,","HRA,IMAGE,")
    if name=="rules":
        mk=hrp.render(name).replace("pd prep pair","pd pair")
        mk=once(mk,"--align 8 $<.sym\n","--align 8 $<.sym --align 524288 obj/carrier.bin\n")
        mk=once(mk,"zhash $@\n","zhash $@ obj/carrier.bin\n")
        return mk.replace("haidass_row_pair","haidass_pair_active").replace("T64 Haidass pair","T64 Haidass PI pair")
    if name=="embed":
        return ".section .rodata\n"+"".join(
            f'.balign 16\n.globl {t}_start,{t}_end\n{t}_start:\n.incbin "obj/{t}.bin"\n{t}_end:\n'
            for t in ("pd","pair"))
    if name not in ("guest","host"):raise ValueError(name)
    raw=hrp.render(name).replace("HRP,","HRA,")
    front=position(raw[:raw.index("/* Original first gate/up slab.")])
    layout=(HERE/"active.h").read_text()
    oracle=part(raw,"static unsigned row_at(","/* sample_span")
    common=front+layout+oracle
    if name=="host":
        check=(HRP/"host.c").read_text().replace("HRP,","HRA,")
        check=once(check,"int main(void)","static int verify_pair(void)")
        check=once(check,"panel->base!=CURRENT || ","")
        return common+check+(HERE/"carrier.c").read_text()
    runtime=part(raw,'#line 1 "crash_recovery.h"',"/* Every case starts")
    runtime=once(runtime,"pd_start[],pd_end[],prep_start[],prep_end[],pair_start[],pair_end[]",
                 "pd_start[],pd_end[],pair_start[],pair_end[]")
    runtime=once(runtime,"{pd_start,pd_end},{prep_start,prep_end},{pair_start,pair_end}",
                 "{pd_start,pd_end},{pair_start,pair_end}")
    return common+runtime+(HERE/"guest.c").read_text()


if __name__=="__main__":sys.stdout.write(render(sys.argv[1]))

# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.130
