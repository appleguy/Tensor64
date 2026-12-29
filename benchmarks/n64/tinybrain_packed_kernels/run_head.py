"""Standalone packed Q6 head. Offline host, combined, build, linked, ares, costs."""
import subprocess
import sys

import run_router as runner

base = runner.base
HERE = base.HERE
base.BUILD = "/Volumes/NVM/T64-build/tinybrain-packed-head-20261228"
runner.RULES = runner.attention.RULES.replace("attention", "head") + """
combined:
\t$(N64_CC) $(N64_CFLAGS) $(FEATURES) -O3 -fno-fast-math -ffp-contract=off -x c -c - -o obj/combined.o
\t$(N64_GCCPREFIX_TRIPLET)nm -S obj/combined.o | awk '/ T tb_pk_/{print}'
"""
FLAGS = "#define TB_PK_HEAD_AUDIT\n"


def checks():
    code = base.source(HERE / "check.c")
    test = base.source(HERE / "check_head.inc")
    marker = "    errors += !tb_pk_drain(&sp);"
    assert code.count(marker) == 1 and code.count("int main(void)") == 1
    return code.replace("int main(void)", test+"\nint main(void)").replace(
        marker, "    errors += check_head();\n" + marker)


def linked():
    base.mac(base.BUILD, "python3", "-B", "-", data=r"""
from pathlib import Path
rom = Path("tinybrain_packed_kernels.z64").read_bytes()
syms = {}
for line in Path("cpu.nm").read_text().splitlines():
    t = line.split()
    if t[-1].startswith(("tb_pk_", "head_buf", "strip_raw")):
        syms[t[-1]] = int(t[0],16), int(t[1],16) if len(t)==4 else 0
for symbol, pc in (("strip",0), ("head",2048)):
    start = syms["tb_pk_"+symbol+"_start"][0]
    size = syms["tb_pk_"+symbol+"_end"][0] - start
    assert start%16 == 0 and 0 < size <= 2048 and size%8 == 0
    print("image", symbol, hex(start), size, "IMEM", hex(pc))
image = Path("obj/head.bin").read_bytes()
assert len(image)==size and rom.count(image)==1
for name, expected in (("head_buf",3360), ("strip_raw",2496)):
    ptr, size = syms[name]
    assert ptr%16 == 0 and size == expected
    print(name,hex(ptr),size)
for name in ("tb_pk_head_begin","tb_pk_head_band","tb_pk_head_finish","tb_pk_project_q6_strip","tb_pk_drain"):
    print(name,hex(syms[name][0]),syms[name][1])
print("ROM",len(rom),"selector instances",rom.count(image))
""")


def costs():
    sys.path.insert(0, str(HERE.parents[2]))
    from codesign.tick_e2e.imem_paging import ImemPageModel
    model = ImemPageModel().halted
    size = int(subprocess.check_output(
        ["fleet-ssh", "-C", base.BUILD, "mac.local", "stat", "-f", "%z", "obj/head.bin"],
        text=True))
    assert 0 < size <= 2048 and size % 8 == 0
    lo, hi = model.interval_ticks(size)
    print(f"SIM,selector_imem_bytes={size},count={model.predict_ticks(size):.3f},"
          f"lo={lo:.3f},hi={hi:.3f},loads_per_head=1")
    for width in (104, 832):
        print(f"HEAD,rows=32000,packet_bytes={32000*630},projection_launches={308*3},"
              f"window={width*4},extra_launches={(32000+width-1)//width},"
              f"extra_score_dma={32000*4},last_rows={32000%width}")


def build(mode):
    if mode == "ares":
        return base.ares()
    if mode == "linked":
        return linked()
    if mode == "costs":
        return costs()
    if mode not in ("host", "combined", "build"):
        raise ValueError(mode)
    base.mac("/Volumes/NVM/T64-build", "mkdir", "-p", base.BUILD + "/obj")
    kernel = base.source(HERE / "head.c")
    if mode == "combined":
        return runner.make_extra("combined", "#define TB_PK_HEAD_WITH_SOFTMAX\n"
                                 "#define TB_PK_SM_WITH_ACTIVATION\n" + kernel)
    kernel = "#define TB_PK_AUDIT\n" + FLAGS + kernel
    if mode == "host":
        return base.make("host", "#define TB_PK_HOST_TEST\n#define reduce reduce_kernel\n"
                         + kernel + "\n#undef reduce\n" + checks())
    runner.make_extra("head", (HERE / "head.S").read_text())
    base.make("kernels", kernel)
    base.make("check", "#define TB_PK_N64_CHECK\n" + FLAGS + checks())
    base.make("embed", (HERE / "embed.S").read_text() +
              '\n#define TB_PK_HEAD_BIN "obj/head.bin"\n' +
              (HERE / "head_embed.S").read_text())
    for target, name in (("sc64aux", "sc64aux.c"), ("crash_recovery", "crash_recovery.c"),
                         ("status", "common/t64_status.c")):
        base.make(target, subprocess.check_output(
            [sys.executable, "-B", "emit.py", "sdk/" + name],
            cwd=HERE.parent / "sol5_submit_v1", text=True))
    base.make(base.ROM)
    base.make("audit")


if __name__ == "__main__":
    build(sys.argv[1])
