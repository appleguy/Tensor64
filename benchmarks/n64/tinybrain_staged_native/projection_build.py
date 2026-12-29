"""Live b18 trace with the pinned ordered HALF strip and SP selector."""
import subprocess
import sys
import build
import mixed_build
from mixed_direct_build import edit
from mixed_trace_build import trace_variant

HEAD = "a7d188d89c4c6260aea856deb0a9960d1a809272"
BIN = "/Volumes/NVM/T64-build/tinybrain-packed-head-20261228/obj/head.bin"
DIGEST = "ddacf481a88c6e354f2c8aa62d34f1198c9006392b1efd1393f3b64e485a20bc"


def donor(name):
    return subprocess.check_output(["git","show",HEAD+":benchmarks/n64/tinybrain_packed_kernels/"+name],
                                   cwd=build.N64,text=True)


def projection(unit,data):
    data=trace_variant(unit,data)
    if unit.name=="embed.S":
        return data+'\n#define TB_PK_HEAD_BIN "'+BIN+'"\n'+donor("head_embed.S")
    header=donor("head.h").replace('#include "packed_kernels.h"', '')
    if unit.name=="packed_kernels.c":
        return edit(edit(donor("head.c"),'#include "packed_kernels.c"',data),
                    '#include "head.h"',header)
    if unit.name=="tinybrain.c":
        code=header+"\n"+(build.HERE/"projection.inc").read_text()+"\n"
        data=edit(data,"static int attention_rows(",code+"\nstatic int attention_rows(")
        return edit(data,"const struct matvec scan = {.in=tile[0].x, .out=NULL};\n"
                    "    return project(table, D, TB_VOCAB, &scan, 1);",
                    "return output_head(tile[0].x);")
    if unit.name!="native.c":
        return data
    data=edit(data,"static unsigned ready_count,landed_mark[4];","""
extern void tbmr_sample(unsigned *);
static unsigned owner,extra[4][9];
static unsigned ready_count,landed_mark[4];
static bool allowed(size_t bytes)
{
    return (owner==5 && bytes==PACKET) ||
           (owner==9 && (bytes==65536 || bytes==45568));
}
static void projected(unsigned i)
{
    unsigned *a=extra[i],*b=extra[i+1];
    debugf("TBMH,PROJ,i=%u,heads=%u,scans=%u,done=%u,d4=%u,d6=%u,djobs=%u,attn=%u,ajobs=%u,drains=%u\\n",
        i,b[0]-a[0],b[1]-a[1],b[2]-a[2],b[3]-a[3],b[4]-a[4],b[5]-a[5],b[6]-a[6],b[7]-a[7],b[8]-a[8]);
}""")
    data=edit(data,".bytes=PACKET, .direct_ready", ".bytes=65536, .direct_ready")
    if data.count("n!=PACKET")!=2:
        raise ValueError("packet size checks")
    data=data.replace("n!=PACKET","!allowed(n)")
    # All projection callbacks require a coherent direct read, no bounce.
    start=data.index("if (ready_count==before)")
    end=data.index("++current.reads;",start)
    data=data[:start]+"if (ready_count!=before+1 || copies!=prior_copies) return -1;\n    if (owner==5) "+data[end:]
    data=edit(data,"tbmt_mark(i,mark[i].tick);","tbmt_mark(i,mark[i].tick); tbmr_sample(extra[i]);")
    data=edit(data,"report_ops(i);","report_ops(i); projected(i);")
    data=edit(data,"ready_count!=current.reads", "extra[3][2]!=2 || ready_count!=current.reads+extra[3][0]")
    return (data.replace("TBMT,","TBMH,").replace('"TBMT"','"TBMH"')
            .replace('"tbmt28"','"tbmh28"')
            .replace('"tinybrain_staged_mixed_trace"','"tinybrain_staged_mixed_head"'))


def configure(name):
    mixed_build.configure()
    build.MAC="/Volumes/NVM/T64-build/tinybrain-staged-mixed-"+name+"-20261228"
    build.NAME="tinybrain_staged_mixed_"+name
    build.TRANSPORT="48ec684ea02c8f22f2e4d31ad80a667572c29e83"
    got=build.remote("zhash",BIN,directory="/Volumes/NVM",capture=True)
    if got.split()[0]!=DIGEST:
        raise ValueError("head selector image")


if __name__=="__main__":
    configure("head")
    {"build":lambda:build.build(mixed=True,adapt=projection),
     "ares":lambda:build.ares("TBMH")}[sys.argv[1]]()

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24
