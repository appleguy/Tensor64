"""Offline only. Run host, combined, build, linked, ares and costs.

The reader's CPU expf control and the FP16 history comparison come from
run_attention's pinned reader. The elapsed emulator Counts are diagnostic.
"""
import re
import subprocess
import sys

import run_router as runner

base = runner.base
attention = runner.attention
HERE = base.HERE
base.BUILD = "/Volumes/NVM/T64-build/tinybrain-packed-softmax-20261228"
runner.RULES = attention.RULES + attention.RULES.replace("attention", "softmax") + """
combined:
\t$(N64_CC) $(N64_CFLAGS) $(FEATURES) -O3 -fno-fast-math -ffp-contract=off -x c -c - -o obj/combined.o
\t$(N64_GCCPREFIX_TRIPLET)nm -S obj/combined.o | awk '/ T tb_pk_/{print}'
"""
FLAGS = "#define TB_PK_SM_AUDIT\n#define TB_PK_SM_CLOCK\n"


def checks():
    code = base.source(HERE / "check.c")
    test = (attention.reader_oracle() + base.source(HERE / "check_attention.inc")
            + base.source(HERE / "check_softmax.inc"))
    point = "            errors += check_q8(i == 0 ? TB_PK_Q8_A12 : TB_PK_Q8_A8);"
    assert code.count(point) == 1 and code.count("int main(void)") == 1
    return code.replace("int main(void)", test + "\nint main(void)").replace(
        point, point + "\n            if (!i) errors += check_softmax();")


def linked():
    base.mac(base.BUILD, "python3", "-B", "-", data=r"""
from pathlib import Path
rom = Path("tinybrain_packed_kernels.z64").read_bytes()
syms = {}
for line in Path("cpu.nm").read_text().splitlines():
    t = line.split()
    if t[-1].startswith(("tb_pk_", "sm_")):
        syms[t[-1]] = int(t[0],16), int(t[1],16) if len(t)==4 else 0
for name, symbol, pc in (("attention","att",0), ("softmax","sm",2048)):
    image = Path("obj/"+name+".bin").read_bytes()
    start = syms["tb_pk_"+symbol+"_start"][0]
    size = syms["tb_pk_"+symbol+"_end"][0] - start
    assert start%16 == 0 and 0 < size == len(image) <= 2048 and size%8 == 0
    assert rom.count(image)==1
    print("image", name, hex(start), size, "IMEM", hex(pc))
for name, expected in (("sm_scores",1536), ("sm_lut",1040)):
    ptr, size = syms[name]
    assert ptr%16 == 0 and size == expected
    print(name,hex(ptr),size)
lines = Path("cpu.lst").read_text().splitlines()
active = False
count = 0
for i,line in enumerate(lines):
    if "<" in line and line.endswith(">:"):
        active = any(marker in line for marker in ("<sm_","<tb_pk_attend_sm","<tb_pk_sm_test"))
    if "mfc0" in line and "c0_count" in line and active:
        assert lines[i+1].strip() == "..."
        assert int(lines[i+2].split(":")[0],16) - int(line.split(":")[0],16) == 20
        count += 1
assert count >= 4
print("ROM",len(rom),"hardened Count reads",count)
""")


def costs():
    sys.path.insert(0, str(HERE.parents[2]))
    from codesign.tick_e2e.imem_paging import ImemPageModel
    model = ImemPageModel().halted
    size = int(subprocess.check_output(
        ["fleet-ssh", "-C", base.BUILD, "mac.local", "stat", "-f", "%z", "obj/softmax.bin"],
        text=True))
    assert 0 < size <= 2048 and size % 8 == 0
    lo, hi = model.interval_ticks(size)
    print(f"SIM,halted_imem_bytes={size},count={model.predict_ticks(size):.3f},"
          f"lo={lo:.3f},hi={hi:.3f},loads_per_attend=1")
    for n in (24, 128):
        data = 4*(1040 + 24*((n+7) & ~7))
        print(f"DMA,live={n},extra_launches=4,data={data},including_imem={data+size}")


def build(mode):
    if mode == "costs":
        return costs()
    if mode == "ares":
        return base.ares()
    if mode == "linked":
        return linked()
    if mode not in ("host", "combined", "build"):
        raise ValueError(mode)
    base.mac("/Volumes/NVM/T64-build", "mkdir", "-p", base.BUILD + "/obj")
    lut = (HERE / "softmax.c").read_text().split("sm_lut[260] = {")[1].split("};")[0]
    assert list(map(int, re.findall(r"[0-9]+", lut))) == [round(2**(24-j/256)) for j in range(257)]
    kernel = base.source(HERE / "softmax.c")
    if mode == "combined":
        return runner.make_extra("combined", "#define TB_PK_SM_WITH_ACTIVATION\n" + kernel)
    kernel = "#define TB_PK_AUDIT\n" + FLAGS + kernel
    if mode == "host":
        return base.make("host", "#define TB_PK_HOST_TEST\n#define reduce reduce_kernel\n"
                         + kernel + "\n#undef reduce\n" + checks())
    embed = (HERE / "embed.S").read_text()
    for name, symbol in (("attention", "ATT"), ("softmax", "SM")):
        runner.make_extra(name, (HERE / (name+".S")).read_text())
        embed += f'\n#define TB_PK_{symbol}_BIN "obj/{name}.bin"\n'
        embed += (HERE / (name+"_embed.S")).read_text()
    base.make("kernels", kernel)
    base.make("check", "#define TB_PK_N64_CHECK\n" + FLAGS + checks())
    base.make("embed", embed)
    for target, name in (("sc64aux", "sc64aux.c"), ("crash_recovery", "crash_recovery.c"),
                         ("status", "common/t64_status.c")):
        base.make(target, subprocess.check_output(
            [sys.executable, "-B", "emit.py", "sdk/" + name],
            cwd=HERE.parent / "sol5_submit_v1", text=True))
    base.make(base.ROM)
    base.make("audit")


if __name__ == "__main__":
    build(sys.argv[1])
