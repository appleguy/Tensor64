"""Time the existing projection → SwiGLU → down handoff on preloaded operands."""
import subprocess
import sys

import expert
import run as timed
from run import BASE, HERE

REV = "b469117e4fbe73f97407f1a437a8755f2a6d55e7"
timed.NAME = "tinybrain_sync_swiglu"
timed.BUILD = "/Volumes/NVM/T64-build/tinybrain-sync-swiglu-r2-20261228"
timed.END = "TBSW,END,cases=4,runs=4,bad=0,drain=1"


def guest(base):
    source = expert.fixture(base, False)
    prefix = source.split("#define DOWN_HALF")[0]
    cpu = source[source.index("static void activate("):source.index("/* Independent native-row")]
    # Keep one CPU loop. Inlining twice let one call site conflict with expf.
    cpu = cpu.replace("static void activate(", "static __attribute__((noinline,noclone)) void activate(")
    timing = (HERE/"timed.inc").read_text()
    head = timing[timing.index("static inline unsigned tbpt_count"):timing.index("static void finish_guest")]
    finish = (timing[timing.index("static void finish_guest"):timing.index("    for (unsigned i=0;i<used;")]
              + "    emit();\n" + timing[timing.index("    if (bad)\n"):timing.index("static bool timed_prepare")])
    finish = finish.replace("TBPT,", "TBSW,").replace("tbpt28","tbsw28")
    finish = finish.replace("cases=18,runs=5", "cases=4,runs=4")
    return (prefix+"\n#define TB_PK_SW_CLOCK\n"+base.source(BASE/"swiglu.h")+head+cpu+
            (HERE/"swiglu.inc").read_text().replace("/* HANDBACK */",finish))


if __name__ == "__main__":
    base = timed.donor()
    for name in ("swiglu.h","swiglu.c","swiglu.S","swiglu_embed.S"):
        if subprocess.check_output(["git","show",f"{REV}:benchmarks/n64/{BASE.name}/{name}"],
                                   cwd=HERE) != (BASE/name).read_bytes():
            raise ValueError("kernel revision changed: "+name)
    timed.guest = guest
    {"build": lambda: timed.build(base,swiglu=True), "ares": lambda: timed.ares(base),
     "guest": lambda: print(guest(base))}[sys.argv[1]]()
