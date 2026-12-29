"""Run both b18 guest bindings against Flux publisher views, no image copies."""
import subprocess
import sys
import build
from projection_build import projection, configure
from all_build import all_variant

WORK = "/mnt/d/t64/b18-projection-host-20261228"
PY = "/mnt/d/t64/lmeval-20261226/venv/bin/python"
N64 = build.N64


def flux(*args, data=None, directory=WORK):
    subprocess.run(["fleet-ssh","-C",directory,"flux",*args], input=data, text=True, check=True)


def model():
    # Use the original signed V6C host tile equations, changing the storage
    # references to point into the caller's prepared input and return array.
    c = subprocess.check_output(["git","show","d0008c617:benchmarks/n64/v6_consumer_v1/consumer.c"],
                                cwd=N64,text=True)
    c = c[c.index("static void model_tile("):]
    body = c[c.index("for (unsigned l = 0; l < LANES;"):c.index("\nint main(")]
    return """\nvoid tb_pk_test_tile(const struct tb_pk_input *input,unsigned s,const uint8_t *w,uint16_t *raw) {
    enum { K=256, LANES=8 };
    """ + (body.replace("p.q6","(input->format != TB_PK_Q4)")
              .replace("acts6[s].code","input->act.q6[s].code")
              .replace("acts4[s].pair","input->act.q4[s]")
              .replace("acts4[s].sum[g]","input->act.q4[s][256+g]")
              .replace("signed_byte(","(int8_t)(").replace("returned[i].words","raw"))


def reader():
    exporter=(build.CORE/"export_v8.py").read_text()
    return """import subprocess,sys,os,struct,socket
from gguf import GGUFReader
from types import SimpleNamespace
stripe=SimpleNamespace(BAND_BYTES=64*24*34, VALUE_BANDS=4)
assert socket.gethostname().split('.')[0]=='flux'
""" + exporter[exporter.index("IMAGE_BYTES ="):exporter.index("def write_segment")] + r"""
root='/mnt/d/t64/hf/hub/models--nkthebass--tinybrainbot-360m-a75m-v6-think/snapshots/97075ade5107b384c1587ae6365dc40ecb754d72/tinybrainbot-360m-a75m-v6-think-'
q4=GGUFReader(root+'Q4_K_M.gguf','r')
q8=GGUFReader(root+'Q8_0.gguf','r')
segments=list(stripe32_segments(q4,q8,stripe32=False))
with subprocess.Popen(['./'+sys.argv[1]],stdin=subprocess.PIPE,stdout=subprocess.PIPE) as run:
    for line in run.stdout:
        off,n=map(int,line.split())
        assert 0<=off<IMAGE_BYTES and 0<n<=65536
        for base,view in segments:
            start=max(base,off)
            end=min(base+len(view),off+n)
            if start<end:
                run.stdin.write(memoryview(view)[start-base:end-base])
        if off+n>IMAGE_BYTES: run.stdin.write(bytes(off+n-IMAGE_BYTES))
        run.stdin.flush()
    if run.wait(): raise SystemExit('decoder failed')
"""


def main(name):
    configure(name)
    full=name!="head"
    variant=all_variant if full else projection
    flux("mkdir","-p",WORK,directory="/mnt/d/t64")
    objs=[]
    flags=["-std=c11","-O2","-fno-fast-math","-ffp-contract=off","-DTB_V8","-DTB_CONTEXT=128",
           "-DTB_PACKED_GATE","-DTB_PACKED_EXECUTOR","-DTB_PK_HOST_TEST","-DTB_PK_ENABLE_Q8"]
    if full:
        flags.append("-DALL_ROLES")
    if name=="three":
        flags.append("-DTHREE_STEPS")
    if name=="boundary":
        flags.append("-DCHECK_BOUNDARY")
    for unit in [build.CORE/(s+".c") for s in ("tinybrain","v8_live_bind","v8_executor",
                    "v8x_trace","v8_staged_file","vocab")]+[N64/"tinybrain_packed_kernels/packed_kernels.c"]:
        text=build.source(unit)
        if unit.name in ("tinybrain.c","packed_kernels.c"):
            text=variant(unit,text)
        if unit.name=="tinybrain.c":
            guest=(build.HERE/"native.c").read_text()
            text+="\n"+build.source(build.CORE/"v8_staged_file.h")+build.EXTRA["linked.inc"]
            text+="\n"+guest[guest.index("static const int prompt"):guest.index("_Static_assert(sizeof prompt")]
            text+=(build.HERE/"three_steps.inc").read_text()
            text+=(build.HERE/"host_projection.inc").read_text()
        if unit.name=="packed_kernels.c":
            text+=model()
        obj=name+"-"+unit.stem+".o"
        flux("env","TMPDIR="+WORK,"gcc",*flags,"-pipe","-x","c","-c","-","-o",obj,data=text)
        objs.append(obj)
    flux("env","TMPDIR="+WORK,"gcc",*objs,"-lm","-o",name)
    flux("env","PYTHONPATH=/home/tech/llama.cpp/gguf-py",PY,"-B","-",name,data=reader())
    flux("rm","--",name,*objs)


if __name__=="__main__":
    if sys.argv[1] not in ("head","all","three","boundary"):
        raise SystemExit("head|all|three|boundary")
    main(sys.argv[1])

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24
