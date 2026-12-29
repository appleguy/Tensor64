"""Offline matched TBRF / TBSW / native-gate SP test. No reader edits."""
import math
import re
import subprocess
import sys

import run_router as runner

base = runner.base
HERE = base.HERE
base.BUILD = "/Volumes/NVM/T64-build/tinybrain-packed-gate-sigmoid-20261228"
READER = "18b26788945646a08957272f36c129132f2077f7"
FLAGS = "#define TB_PK_GS_AUDIT\n#define TB_PK_GS_CLOCK\n"
runner.RULES = "".join(runner.attention.RULES.replace("attention", name)
                       for name in ("swiglu", "gate_sigmoid")) + """
combined:
\t$(N64_CC) $(N64_CFLAGS) $(FEATURES) -O3 -fno-fast-math -ffp-contract=off -x c -c - -o obj/combined.o
\t$(N64_GCCPREFIX_TRIPLET)nm -S obj/combined.o | awk '/ T tb_pk_/{print}'
"""


def verify_table():
    def x(i):
        return i/64 if i < 256 else (i-128)/32 if i < 384 else (i-320)/8

    def f(t):
        return (1 << 24) / (1 + math.exp(t))

    src = (HERE / "gate_sigmoid.c").read_text().split("gs_lut[468] = {")[1].split("};")[0]
    table = [int(v, 16) for v in re.findall(r"0x([0-9a-f]+)u", src)]
    expected = []
    for i in range(465):
        a, b = f(x(i)), f(x(i+1))
        c = round(2*(a+b-2*f((x(i)+x(i+1))/2)))
        d = round(a)-round(b)
        assert 0 <= c <= 255 and c <= d <= 65535
        # p <= 65536-u. Thus u*d+p*c <= 65536*d, so no Q24 underflow.
        assert d*65536+32768 < 2**32
        expected.append((c << 24) + round(a))
    assert table == expected + [0]  # Next knot explicit, two zero pads implicit.
    print("TABLE,entries=465,bytes=1872,ok=1", flush=True)


def checks():
    src = base.source(HERE / "check.c")
    native = subprocess.check_output(
        ["git", "show", READER+":benchmarks/n64/tinybrain/tinybrain.c"], cwd=HERE, text=True)
    a = native.index("        for (int i = 0; i < HIDDEN; ++i) {\n            float a = gate[i], t")
    loop = native[a:native.index("        jobs[j] = (struct matvec)", a)]
    # Same 16 gate/up bands and native Q6 trailers as TBSW. Extend the
    # native oracle to arbitrary activation peaks, without using tb_pk_prepare.
    def edit(old, new):
        nonlocal src
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    edit("static unsigned code(shape", "static unsigned gs_band, gs_fixture_active;\nstatic unsigned code(shape")
    edit("    unsigned limit = p.q6 ? 63 : 15;", "    r += 64*gs_band;\n    unsigned limit = p.q6 ? 63 : 15;")
    edit("0x2400 |", "(gs_fixture_active ? 0x0800 : 0x2400) |")
    edit("0x2000 |", "(gs_fixture_active ? 0x0400 : 0x2000) |")
    edit("                block[208] = word & 255;", """                if (gs_fixture_active) word = read16(block + 208);
                block[208] = word & 255;""")
    edit("        const float inv = s == 1 ? 127.0f : -127.0f;", """        float peak = 0;
        for (unsigned j=0; j<K; ++j)
            if (fabsf(inputs[s][j])>fabsf(peak)) peak=inputs[s][j];
        const float inv = peak==0 ? 0 : -127.f/peak;""")
    edit("const float da = 1.0f / inv,", "const float da = inv==0 ? 0 : 1.0f / inv,")
    edit("void tb_pk_audit_tile(", """static bool capture_down;
static int32_t captured[16][2][8];
void tb_pk_audit_tile(""")
    edit("            raw_errors += measured != oracle[i][plane][lane];",
         """            if (capture_down && i<16) captured[i][plane][lane]=measured;
            else raw_errors += measured != oracle[i][plane][lane];""")
    test = base.source(HERE / "check_gate_sigmoid.inc").replace("/* CPU LOOP */", loop)
    edit("int main(void)", test+"\nint main(void)")
    marker = "    errors += !tb_pk_drain(&sp);"
    edit(marker, "    errors += gs_check();\n"+marker)
    return src


def linked():
    base.mac(base.BUILD, "python3", "-B", "-", data=r"""
from pathlib import Path
rom = Path("tinybrain_packed_kernels.z64").read_bytes()
syms = {}
for line in Path("cpu.nm").read_text().splitlines():
    t = line.split()
    if t[-1].startswith(("tb_pk_", "gs_lut", "gs_output", "gs_native")):
        syms[t[-1]] = int(t[0],16), int(t[1],16) if len(t)==4 else 0
for name in ("q4","q6","strip","q8","gs"):
    start = syms["tb_pk_"+name+"_start"][0]
    size = syms["tb_pk_"+name+"_end"][0] - start
    assert start%8 == 0 and 0 < size <= 2048 and size%8 == 0
    print("image",name,hex(start),size,"IMEM",hex(2048 if name=="gs" else 0))
image = Path("obj/gate_sigmoid.bin").read_bytes()
assert len(image)==size and rom.count(image)==1
for name,n in (("gs_output",2048),("gs_lut",1872)):
    address,size=syms[name]
    assert address%16==0 and size==n
    print(name,hex(address),size)
for name in ("tb_pk_gate_sigmoid","tb_pk_swiglu","tb_pk_prepare","tb_pk_project","tb_pk_drain"):
    print(name,hex(syms[name][0]),syms[name][1])
lines=Path("cpu.lst").read_text().split("<tb_pk_gate_sigmoid>:\n")[1].split("\n\n")[0].splitlines()
for i,line in enumerate(lines):
    if "mfc0" in line:
        assert "c0_count" in line and lines[i+1].strip()=="..."
        assert int(lines[i+2].split(":")[0],16)-int(line.split(":")[0],16)>=20
assert sum("mfc0" in line for line in lines)>=8
print("ROM",len(rom),"instances",rom.count(image),"count_reads",sum("mfc0" in s for s in lines))
""")


def build(mode):
    verify_table()
    if mode == "table":
        return
    if mode == "ares":
        return base.ares()
    if mode == "linked":
        return linked()
    if mode not in ("host", "combined", "build"):
        raise ValueError(mode)
    base.mac("/Volumes/NVM/T64-build", "mkdir", "-p", base.BUILD + "/obj")
    kernel = base.source(HERE / "gate_sigmoid.c")
    if mode == "combined":
        return runner.make_extra("combined", "#define TB_PK_GS_HEAD\n"+kernel)
    kernel = "#define TB_PK_AUDIT\n"+FLAGS+kernel
    if mode == "host":
        return base.make("host", "#define TB_PK_HOST_TEST\n#define reduce reduce_kernel\n"
                         +kernel+"\n#undef reduce\n"+checks())
    embed = (HERE/"embed.S").read_text()
    for name, macro in (("swiglu", "SW"), ("gate_sigmoid", "GS")):
        runner.make_extra(name, (HERE/(name+".S")).read_text())
        embed += f'\n#define TB_PK_{macro}_BIN "obj/{name}.bin"\n'+(HERE/(name+"_embed.S")).read_text()
    base.make("kernels", kernel)
    base.make("check", "#define TB_PK_N64_CHECK\n"+FLAGS+checks())
    base.make("embed", embed)
    for target, name in (("sc64aux", "sc64aux.c"), ("crash_recovery", "crash_recovery.c"),
                         ("status", "common/t64_status.c")):
        base.make(target, subprocess.check_output(
            [sys.executable, "-B", "emit.py", "sdk/"+name],
            cwd=HERE.parent/"sol5_submit_v1", text=True))
    base.make(base.ROM)
    base.make("audit")


if __name__ == "__main__":
    build(sys.argv[1])
