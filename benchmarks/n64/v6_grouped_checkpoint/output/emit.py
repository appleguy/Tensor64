"""Keep live34, the concurrent reader and the normal strip reducer fixed."""
import importlib.util
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
NAME = "v6_output_checkpoint"
MAC = "v6-output-checkpoint-aligned-20261228"
PIN = "ad566a565cc10d0fec47a926f68a676d14959262"
BASE = "v6_qkv_reduce"
ARMS = "coococcoco"


def module(path):
    spec = importlib.util.spec_from_file_location(path.parent.name+"_emit", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


shared = module(HERE.parent/"emit.py")
once = shared.once


def source(name):
    return shared.pinned(BASE, PIN, name)


source("emit.py")
base = module(HERE.parents[1]/BASE/"emit.py")


def derived(src):
    return (src.replace(BASE, NAME).replace(base.MAC_PIN, MAC).replace("V6QR,", "V6OP,")
            .replace("v6qr28", "v6op28").replace("T64 V6 Reduce", "T64 V6 Output CP"))


def compose(kind):
    for name in ("host.inc", "reduce.inc"):
        source(name)
    src = derived(base.compose(kind))
    if kind != "guest":
        return src
    src = shared.boot(src, "V6OP", "enum { GROUP = 32,")
    src = once(src, base.ARMS, ARMS)
    src = once(src, "typedef struct {\n    bool grouped,diagnostic,full,concurrent,special_reduce;",
               """typedef struct { unsigned checked,hit,paid_hit,paid_busy; } probe_log;
typedef struct {
    bool grouped,diagnostic,full,concurrent,special_reduce,check_o;
    probe_log probes[12];""")
    src = once(src, "state.special_reduce=policies[id]=='r';",
               "state.special_reduce=true;\n        state.check_o=policies[id]=='o';")
    # Specialize only the candidate loop. The control pays no per-tile
    # instrumentation, and both follow the original SP and reduction order.
    loop = base.window(src, "static void dual_body(", "typedef struct { unsigned start, prime_end")
    loop = once(loop, "static void dual_body(", "static void checked_body(run_state *r,output_pipe *pipe,unsigned band,")
    loop = once(loop, "            invalidate(m,i-1);", """            invalidate(m,i-1);
        if (next<n && next%3==0)
            opportunity(r,pipe,band,next/3-1);""")
    sweep = base.window(src, "static __attribute__((noinline,noclone)) endpoints sweep(",
                        "static unsigned pattern_word(")
    sweep = once(sweep, "endpoints sweep(", "endpoints checked_sweep(run_state *r,output_pipe *pipe,unsigned band,")
    sweep = once(sweep, "dual_body(p,m,n);", "checked_body(r,pipe,band,p,m,n);")
    sweep = sweep.replace("STAMP(", "STAMP(checked_")
    hook = "static __attribute__((noinline,noclone)) void run_o(run_state *r,timeline *time,unsigned i)"
    src = once(src, hook, (HERE/"opportunity.inc").read_text()+loop+sweep+hook[:-1]+",output_pipe *pipe)")
    src = once(src, "    sweep(shapes[0],&dual4);\n    if (r->diagnostic)\n        time->work",
               """    if (r->check_o)
        checked_sweep(r,pipe,i,shapes[0],&dual4);
    else
        sweep(shapes[0],&dual4);
    if (r->diagnostic)
        time->work""")
    src = once(src, "run_o(r,time,i);", "run_o(r,time,i,&pipe);")
    src = once(src, '    debugf("V6OP,CHECK,', r'''    if (r->diagnostic)
        for (unsigned i=0;i<12;++i) {
            const probe_log *d=&r->probes[i];
            debugf("V6OP,PROBE,id=%u,band=%u,checked=%u,hit=%u,paid_hit=%u,paid_busy=%u\n",
                   id,i,d->checked,d->hit,d->paid_hit,d->paid_busy);
        }
    debugf("V6OP,CHECK,''')
    return src.replace("V6 ordered layer", "V6 output checkpoint")


if __name__ == "__main__":
    print(compose(sys.argv[1]), end="")
