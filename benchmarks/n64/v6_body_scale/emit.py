"""Compose the accepted V6B dual-bank and guarded PI harness in memory."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
BANK = HERE.parent / "v6_bank_pi"
PIN = "c6718b86a5721a2634084c1a16d39c738e448d79"


def blob(name):
    return subprocess.check_output(
        ["git", "cat-file", "blob", f"{PIN}:benchmarks/n64/v6_bank_pi/{name}"],
        cwd=HERE, text=True,
    )


def bank(command):
    for name in ("emit.py", "guest.inc", "geometry.h"):
        if (BANK / name).read_text() != blob(name):
            raise ValueError(f"V6B file {name} differs from its pin")
    return subprocess.check_output(
        [sys.executable, "-B", "emit.py", command], cwd=BANK, text=True
    ).replace("V6B,", "V6D,")


def local(name):
    return (HERE / name).read_text()


def once(s, old, new):
    if s.count(old) != 1:
        raise ValueError(f"expected one V6B fragment: {old!r}")
    return s.replace(old, new)


def geometry():
    s = once(blob("geometry.h"), "SHAPES = 4", "SHAPES = 3")
    s = once(s, "{28416,28416,18944,26880}", "{28416,28416,28416}")
    return once(s, "return ASSET+shape_id*PI_PAGE;", "(void)shape_id; return ASSET;")


def core(s):
    begin = s.index('    {"gate4",')
    end = s.index("\n};", begin)
    s = s[:begin] + '    {"q2b10",64,3,1,false}, {"k10b1",64,3,1,false}, {"o",64,3,1,false},' + s[end:]
    s = once(s, "#include <stdio.h>\n#include <string.h>", "#include <stdio.h>\n#include <string.h>\n#include <math.h>")
    s = once(s, "static uint16_t outer(unsigned r, unsigned s) { return 0x2400 | (pattern(r,s,0,3)&1023); }",
             local("scales.inc"))
    s = once(s, "dw = half(outer(r,s))", "dw = oracle_half(outer(r,s))")
    s = once(s, "half(minimum(r,s)) * (float)neg", "oracle_half(minimum(r,s)) * (float)neg")
    s = once(s, "static void reduce(shape", local("reduce.inc") + "\nstatic void reduce(shape")
    return once(s, "    else\n        reduce4(dst,", """    else if (!selective_scale || (exact_tiles & (UINT32_C(1) << ix)))
        reduce_exact(dst,&returned[ix],packed.q4[ix].halves+Q4_DMA/2,a);
    else
        reduce4(dst,""")


def guest():
    s = bank("guest")
    s = core(s)
    s = once(s, blob("geometry.h"), geometry() + local("fixture.inc"))
    s = s[:s.rindex("int main(void)")]
    s = once(s, "id=%u,shape=%s,bank=", "id=%u,shape=%s,scale=%c,bank=")
    s = once(s, "completed,p.name,m->banks", "completed,p.name,selective_scale ? 's' : 'w',m->banks")
    s = once(s, "tail_start=%u,work_end=", "tail_start=%u,sp_end=%u,work_end=")
    s = once(s, "c.sp.tail_start,r.tail_start", "c.sp.tail_start,c.sp.end,r.tail_start")
    return s + local("main.inc")


def host():
    s = bank("host")
    s = core(s)
    s = s[:s.index("int main(void)")] + "\n#endif\n#undef main\n"
    return s + geometry() + local("fixture.inc") + local("host.inc")


if __name__ == "__main__":
    name = sys.argv[1]
    if name in ("guest", "host"):
        result = {"guest": guest, "host": host}[name]()
    elif name == "rules":
        result = bank("rules").replace("v6_bank_pi", "v6_body_scale").replace("T64 V6 Bank PI", "T64 V6 Body Scale")
    elif name == "embed":
        result = '''
.section .rodata
.balign 16
.global q4_start,q4_end
q4_start: .incbin "obj/q4.bin"
q4_end:
'''
    elif name == "driver":
        result = blob("build.sh").split("run 'python3 -B -c", 1)[0]
        result = result.replace("v6-bank-pi-20261227", "v6-body-scale-20261227")
        result = result.replace("bank_pi_host", "body_scale_host").replace("v6_bank_pi", "v6_body_scale")
        result = once(result, 'build q6 <"$layout/tile/rsp_q6_tile.S"\n', "")
    else:
        result = bank(name)
    print(result)
