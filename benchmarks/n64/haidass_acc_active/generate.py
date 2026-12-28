"""Reuse pinned HAC PI support and the exact HAF wide controller, in memory."""
from pathlib import Path
import importlib.util
import re
import subprocess
import sys

HERE=Path(__file__).resolve().parent
HAF=HERE.parent/"haidass_acc_family"
PIN="603ea305483146412d522c07568b8ec378c91145"


def pinned(name):
    code=subprocess.check_output(["git","cat-file","blob",
              f"{PIN}:benchmarks/n64/haidass_acc_family/{name}"],cwd=HERE)
    if code!=(HAF/name).read_bytes():
        raise ValueError("changed HAF source: "+name)
    return code.decode()


pinned("generate.py")
spec=importlib.util.spec_from_file_location("haf",HAF/"generate.py")
haf=importlib.util.module_from_spec(spec)
spec.loader.exec_module(haf)
once=haf.once
part=haf.part


def sdk(name):
    return haf.emit.sdk(name).replace("HAC,IMAGE,","HAP,IMAGE,")


def generate(name):
    if name in ("wa","wb"):
        return haf.program(name)
    if name=="embed":
        return ".section .rodata\n"+"".join(
            f'.balign 16\n.globl {tag}_start,{tag}_end\n{tag}_start:\n.incbin "obj/{tag}.bin"\n{tag}_end:\n'
            for tag in ("wa","wb"))
    if name=="rules":
        code=haf.original("Makefile").replace("control peeled","wa wb")
        return code.replace("haidass_acc","haidass_acc_active").replace("T64 Haidass ACC","T64 ACC active PI")
    if name.startswith("sdk/"):
        return sdk(name)
    hac=haf.original("guest.c")
    family=pinned("guest.c")
    section=part(family,"static void prepare(","static void measure(")
    section=once(section,"seed(g->base+payload(g),NULL,GUARD);","seed(NEXT,NULL,BYTES+GUARD);")
    section=once(section,"diff(g->base+payload(g),NULL,GUARD);","diff(NEXT+BYTES,NULL,GUARD);")
    section=once(section,"!((o->pi0|o->pi1)&7u)","o->restored && !(o->idle&7u) && !o->pi_bad")
    helpers={
        "fixture.h":pinned("fixture.h"),
        "synthetic.inc":part(haf.original("fixture.h"),"static void put16","static void make_fixture"),
        "payload.h":(HERE/"payload.h").read_text(),
        "count.inc":part(hac,"static inline unsigned count_read","#define REPORT"),
        "restore.inc":part(hac,"static bool restore_profile(","static void failure("),
        "io.inc":part(hac,"static inline volatile uint8_t *unc(","/* Own the actual arena")+
                 part(hac,"static unsigned diff","static void prepare"),
        "reserve.inc":part(family,"static void reserve(","/* CPU seeding"),
        "upload.inc":part(hac,"static inline void wait_dma","static __attribute__((noinline,noclone)) void transfer"),
        "inspect.inc":part(hac,"static unsigned inspect_sp","static void inspect("),
        "wide.inc":section,
    }
    def expand(m):
        key=m.group(1)
        return include(helpers[key]) if key in helpers else sdk(key)
    def include(text):
        return re.sub('^#include "([^"]+)"$',expand,text,flags=re.M)
    if name=="guest":
        return include((HERE/"guest.c").read_text())
    if name=="host":
        host=pinned("host.c").replace("HAF,HOST","HAP,HOST")
        host=once(host,"s<SHAPES","s<1")
        return include(once(host,"int main(void)","static int check_wide(void)")+
                       "\n"+(HERE/"carrier.c").read_text())
    raise ValueError(name)


if __name__=="__main__":
    sys.stdout.write(generate(sys.argv[1]))

# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.75
