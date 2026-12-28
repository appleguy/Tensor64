"""Stream a matched .38 head control and an autonomous driver of the same tile math."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
DONOR = HERE.parent / "v6_signed_pi"
PIN = "8d8e8ed7bf0f2035a8962accdb93e2c2bdf4f537"
CORPUS = HERE.parents[3] / "codesign/l1-20261211/cycle-12b-20261212/specialists"
TILE = CORPUS / "v6-weight-c128-20261227/layout/tile/rsp_q6_tile.S"


def local(name):
    return (HERE / name).read_text()


def once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"missing specific pinned span: {old}")
    return source.replace(old, new)


def donor(name):
    for file in ("emit.py", "guest.inc", "plan.h", "host.inc"):
        pinned = subprocess.check_output(
            ["git", "cat-file", "blob", f"{PIN}:benchmarks/n64/v6_signed_pi/{file}"],
            cwd=HERE, text=True,
        )
        if (DONOR / file).read_text() != pinned:
            raise ValueError(f"changed .38 donor: {file}")
    return subprocess.check_output([sys.executable,"-B","emit.py",name],cwd=DONOR,text=True)


def guest():
    src = donor("guest")
    src = once(src, "typedef struct {\n    raw_count raw;", local("pipeline.inc")+"\ntypedef struct {\n    raw_count raw;")
    src = once(src, "c.sp = sweep(p,m);", "c.sp = autonom ? sweep_strips(p) : sweep(p,m);")
    src = once(src, "    unsigned setup = count()-setup_start;",
               """    const unsigned imem_start = count();
    const uint8_t *code = autonom ? strip_start : q6_start;
    const uint8_t *end = autonom ? strip_end : q6_end;
    const unsigned len = (uintptr_t)end-(uintptr_t)code;
    if (!len || len > 4096 || (len&7))
        fail("imem_geometry");
    submit(0x1000,code,len,false);
    wait_sp(DMA_FLAGS,0);
    const unsigned imem = count()-imem_start;
    unsigned setup = count()-setup_start;""")
    src = once(src, "unsigned dmem = dmem_check(p,m,tiles);",
               "unsigned dmem = autonom ? strip_dmem_check() : dmem_check(p,m,tiles);")
    src = once(src,"bank=%c,arm=%c,warm=%u,tiles=%u,bytes=%u,setup=%u,issue=",
               "impl=%c,arm=%c,warm=%u,tiles=%u,bytes=%u,setup=%u,imem=%u,issue=")
    src = once(src,"m->banks == 2 ? 'd' : 's',arm,j != 0,tiles,bytes,setup,",
               "autonom ? 'p' : 'd',arm,j != 0,tiles,bytes,setup,imem,")
    src = once(src, "           (unsigned)get_memory_size(),CASES);",
               """           (unsigned)get_memory_size(),PIPE_CASES);
    debugf("V6X,PLAN,impl=%s,arms=%s,rows=104,tiles=39,cart=0x100a1000,dram=0x00600040\\n",
           implementations,pi_arms);""")
    src = once(src, "for (unsigned k = 0; k < LAYOUTS; ++k) {",
               "for (unsigned k = 1; k < 2; ++k) {")
    a = src.index("        const char *schedule = arms(l);")
    b = src.index("\n    }",a)
    src = src[:a] + """        for (unsigned j = 0; j < PIPE_CASES; ++j) {
            autonom = implementations[j] == 'p';
            if (!one_case(p,&dual6,k,j,pi_arms[j],bytes,before,l.scale))
                ++errors;
        }""" + src[b:]
    return src.replace("V6X,", "V6HP,").replace("v6_signed_pi","v6_head_pipeline").replace(
        "v6signedpi27","v6headpipe28").replace("V6 signed PI","V6 head pipeline")


def rsp():
    src = TILE.read_text()
    src = once(src,"empty_entry:\n    break", "empty_entry:\n    b pipeline_entry")
    a = src.index("tile_entry:")
    b = src.index("    addiu t6",a)
    src = src[:a]+"""tile_entry:
pipeline_tile:
    move t0, s6
    move t1, s2
    move t2, s3
    addiu t3, zero, 16
"""+src[b:]
    return once(src,"    break\n    nop\n.balign 8","    jr ra\n    nop\n.balign 8")+"\n"+local("strip.S")


def rules():
    src = donor("rules").replace("v6_signed_pi","v6_head_pipeline").replace("T64 V6 Signed PI","T64 V6 Head Pipeline")
    return once(src,"\nq6:\n","\nq6 strip:\n")


if __name__ == "__main__":
    name = sys.argv[1]
    if name == "guest":
        out = guest()
    elif name == "strip":
        out = rsp()
    elif name == "q6":
        out = TILE.read_text()
    elif name == "rules":
        out = rules()
    elif name == "embed.S":
        out = donor(name) + """
.balign 16
.global strip_start,strip_end
strip_start: .incbin "obj/strip.bin"
strip_end:
"""
    elif name == "host":
        source = donor(name)
        start = source.index("int main(int argc, char **argv)")
        source = source[:start]+local("host_check.inc")+"\n"+source[start:]
        out = once(source,'    if (cases != CASES)', '    if (strip_model() || cases != CASES)')
    else:
        out = donor(name)
    print(out)
