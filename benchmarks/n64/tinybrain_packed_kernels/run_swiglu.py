"""Offline SwiGLU fixture. Use the packed runner's pinned sources in memory."""
import subprocess
import sys

import run_attention as attention

base = attention.base
HERE = base.HERE
base.BUILD = "/Volumes/NVM/T64-build/tinybrain-packed-swiglu-20261228"
RULES = attention.RULES.replace("attention", "swiglu")
FLAGS = "#define TB_PK_SW_CLOCK\n#define TB_PK_SW_AUDIT\n"


def reader_loop():
    source = base.donor("tinybrain/tinybrain.c")
    marker = "        for (int i = 0; i < HIDDEN; ++i) {\n            float a = gate[i];"
    assert source.count(marker) == 1 and "HIDDEN = 512," in source
    a = source.index(marker)
    return source[a:source.index("        jobs[j] = (struct matvec)", a)]


def checks():
    source = base.source(HERE / "check.c")
    # Like the packed expert fixture, vary synthetic weight rows by band and
    # reduce outer scales. Keep all reference/packing/projection logic intact.
    anchor = "static unsigned code(shape p, unsigned r, unsigned s, unsigned j)\n{"
    assert source.count(anchor) == 1
    source = source.replace(anchor, "static unsigned sw_band;\n" + anchor +
                            "\n    if (sw_band) r += 128 * sw_band;")
    source = source.replace("return 0x2400 |", "return (sw_band ? 0x0800 : 0x2400) |")
    source = source.replace("return 0x2000 |", "return (sw_band ? 0x0400 : 0x2000) |")
    case = base.source(HERE / "check_swiglu.inc").replace("/* READER LOOP */", reader_loop())
    call = "        const shape p = shapes[i];"
    assert source.count(call) == 1 and source.count("int main(void)") == 1
    return source.replace("int main(void)", case + "\nint main(void)").replace(
        call, call + "\n        if (i == 0) errors += check_swiglu();")


def linked():
    base.mac(base.BUILD, "python3", "-B", "-", data="""
from pathlib import Path
import re

rom = Path("tinybrain_packed_kernels.z64").read_bytes()
image = Path("obj/swiglu.bin").read_bytes()
symbols = {}
for line in Path("cpu.nm").read_text().splitlines():
    if re.search(r"tb_pk_sw|sw_knots|sw_clean|sw_io|sw_cpu_loop|tb_pk_project$| main$", line):
        print(line)
        parts = line.split()
        symbols[parts[-1]] = int(parts[0], 16), int(parts[1], 16) if len(parts) == 4 else 0
start = symbols['tb_pk_sw_start'][0]
assert start % 16 == 0
assert symbols['tb_pk_sw_end'][0] - start == len(image) <= 4096
assert len(image) % 8 == 0 and rom.count(image) == 1
for name, size in [('sw_knots',1040), ('sw_clean',256), ('sw_io',2112)]:
    assert symbols[name][0] % 16 == 0 and symbols[name][1] == size
lines = Path('cpu.lst').read_text().splitlines()
kernel = lines[lines.index(next(s for s in lines if '<tb_pk_swiglu>:' in s)) + 1:]
kernel = kernel[:kernel.index('')]
for i, insn in enumerate(kernel):
    if 'mfc0' in insn:
        assert 'c0_count' in insn
        assert int(kernel[i+2].split(':')[0],16) - int(insn.split(':')[0],16) == 20
        assert kernel[i+1].strip() == '...'
print('ROM', len(rom), 'IMEM', len(image), 'instances', rom.count(image),
      'count_reads', sum('mfc0' in s for s in kernel))
""")


def build(mode):
    if mode == "ares":
        base.ares()
        return
    if mode == "linked":
        linked()
        return
    if mode not in ("host", "build", "production"):
        raise ValueError(mode)
    base.mac("/Volumes/NVM/T64-build", "mkdir", "-p", base.BUILD + "/obj")
    kernel = base.source(HERE / "swiglu.c")
    if mode == "production":
        base.mac(base.BUILD, "bash", "-ec",
                 'export TMPDIR="$PWD/obj"; export PATH="$2/bin:$PATH"; '
                 'make -f <(printf "%s\\n" "$1") "N64_INST=$2" production',
                 "swiglu", (HERE / "Makefile").read_text() +
                 "\nproduction:\n\t$(N64_CC) $(N64_CFLAGS) $(FEATURES) -O3 "
                 "-fno-fast-math -ffp-contract=off -x c -c - -o obj/production.o\n"
                 "\t$(N64_GCCPREFIX_TRIPLET)nm -u obj/production.o\n",
                 base.SDK, data="#define TB_PK_SW_WITH_ATTENTION\n" + kernel)
        return
    kernel = "#define TB_PK_AUDIT\n" + FLAGS + kernel
    if mode == "host":
        base.make("host", "#define TB_PK_HOST_TEST\n#define reduce reduce_kernel\n"
                  + kernel + "\n#undef reduce\n" + checks())
        return
    base.mac(base.BUILD, "bash", "-ec",
             'export TMPDIR="$PWD/obj"; export PATH="$2/bin:$PATH"; '
             'make -f <(printf "%s\\n" "$1") "N64_INST=$2" swiglu',
             "swiglu", (HERE / "Makefile").read_text() + RULES, base.SDK,
             data=(HERE / "swiglu.S").read_text())
    base.make("kernels", kernel)
    base.make("check", "#define TB_PK_N64_CHECK\n" + FLAGS + checks())
    base.make("embed", (HERE / "embed.S").read_text() +
              '\n#define TB_PK_SW_BIN "obj/swiglu.bin"\n' +
              (HERE / "swiglu_embed.S").read_text())
    for target, name in (("sc64aux", "sc64aux.c"), ("crash_recovery", "crash_recovery.c"),
                         ("status", "common/t64_status.c")):
        base.make(target, subprocess.check_output(
            [sys.executable, "-B", "emit.py", "sdk/" + name],
            cwd=HERE.parent / "sol5_submit_v1", text=True))
    base.make(base.ROM)
    base.make("audit")


if __name__ == "__main__":
    build(sys.argv[1])
