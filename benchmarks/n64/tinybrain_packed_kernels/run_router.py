"""Offline, in-memory extension of the existing packed-kernel checks."""
import re
import subprocess
import sys

import run_attention as attention

base = attention.base
HERE = base.HERE
READER = "246918a76a68247bc3a0117cf75fd437b6d3a89d"
base.BUILD = "/Volumes/NVM/T64-build/tinybrain-packed-router-20261228"
RULES = attention.RULES.replace("attention", "router")
FLAGS = "#define TB_PK_RT_AUDIT\n#define TB_PK_RT_CLOCK\n"


def checks():
    code = base.source(HERE / "check.c")
    src = subprocess.check_output(
        ["git", "show", READER + ":benchmarks/n64/tinybrain/tinybrain.c"],
        cwd=HERE, text=True)
    # Split the actual route function at its scoring/selection boundary.
    # Keep the strict >, expert iteration order, LE loads and expf softmax.
    def function(name):
        return re.search(r"static \w+ " + name + r"\([^\n]+\{.*?\n\}", src, re.S)[0]
    body = function("route")
    loop = body[body.index("    for (int e"):body.index("    /* Softmax")]
    rank = body[body.index("    for (int r"):-1]
    fixture = (base.source(HERE / "check_router.inc")
               .replace("/* READER HELPERS */", function("u32") + "\n" + function("softmax"))
               .replace("/* READER SCORES */", loop)
               .replace("/* READER RANK */", rank))
    point = "            errors += check_q8(i == 0 ? TB_PK_Q8_A12 : TB_PK_Q8_A8);"
    assert code.count(point) == 1 and code.count("int main(void)") == 1
    return code.replace("int main(void)", fixture + "\nint main(void)").replace(
        point, "            if (!i) errors += check_router();\n" + point)


def make_extra(target, data):
    base.mac(base.BUILD, "bash", "-ec",
             'export TMPDIR="$PWD/obj"; export PATH="$2/bin:$PATH"; '
             'make -f <(printf "%s\\n" "$1") "N64_INST=$2" "$3"',
             "router", (HERE / "Makefile").read_text() + RULES, base.SDK, target, data=data)


def linked():
    base.mac(base.BUILD, "python3", "-B", "-", data="""
from pathlib import Path
rom = Path("tinybrain_packed_kernels.z64").read_bytes()
image = Path("obj/router.bin").read_bytes()
syms = {}
for line in Path("cpu.nm").read_text().splitlines():
    fields = line.split()
    sym = fields[-1]
    if sym.startswith(("tb_pk_rt", "tb_pk_router", "rt_")) or sym == "main":
        print(line)
        syms[sym] = int(fields[0],16), int(fields[1],16) if len(fields)==4 else 0
start = syms["tb_pk_rt_start"][0]
assert start % 16 == 0 and syms["tb_pk_rt_end"][0] - start == len(image) <= 4096
assert len(image) % 8 == 0 and rom.count(image) == 1
for name, size in [("rt_act",1536), ("rt_out",96)]:
    assert syms[name][0] % 16 == 0 and syms[name][1] == size
code = Path("cpu.lst").read_text().split("<tb_pk_router_scores>:",1)[1].split("\\n\\n")[0]
lines = code.splitlines()
for i,s in enumerate(lines):
    if 'mfc0' in s:
        assert "c0_count" in s and lines[i+1].strip() == "..."
        assert int(lines[i+2].split(":")[0],16) - int(s.split(":")[0],16) == 20
assert code.count("mfc0") >= 8
print("ROM",len(rom),"IMEM",len(image),"instances",rom.count(image),"Count reads",code.count("mfc0"))
""")


def build(mode):
    if mode == "ares":
        return base.ares()
    if mode == "linked":
        return linked()
    if mode not in ("host", "build", "combined", "ucode"):
        raise ValueError(mode)
    base.mac("/Volumes/NVM/T64-build", "mkdir", "-p", base.BUILD + "/obj")
    if mode in ("ucode", "build"):
        make_extra("router", (HERE / "router.S").read_text())
        if mode == "ucode":
            return
    kernel = base.source(HERE / "router.c")
    if mode == "combined":
        # Compile the optional combined TU without fixture/audit macros.
        return make_extra("combined", "#define TB_PK_RT_WITH_SWIGLU\n"
                          "#define TB_PK_SW_WITH_ATTENTION\n" + kernel)
    kernel = "#define TB_PK_AUDIT\n" + FLAGS + kernel
    if mode == "host":
        return base.make("host", "#define TB_PK_HOST_TEST\n#define reduce reduce_kernel\n"
                         + kernel + "\n#undef reduce\n" + checks())
    base.make("kernels", kernel)
    base.make("check", "#define TB_PK_N64_CHECK\n" + FLAGS + checks())
    base.make("embed", (HERE / "embed.S").read_text() +
              '\n#define TB_PK_RT_BIN "obj/router.bin"\n' +
              (HERE / "router_embed.S").read_text())
    for target, name in (("sc64aux", "sc64aux.c"), ("crash_recovery", "crash_recovery.c"),
                         ("status", "common/t64_status.c")):
        base.make(target, subprocess.check_output(
            [sys.executable, "-B", "emit.py", "sdk/" + name],
            cwd=HERE.parent / "sol5_submit_v1", text=True))
    base.make(base.ROM)
    base.make("audit")


if __name__ == "__main__":
    RULES += """
combined:
	$(N64_CC) $(N64_CFLAGS) $(FEATURES) -O3 -fno-fast-math -ffp-contract=off -x c -c - -o obj/combined.o
	$(N64_GCCPREFIX_TRIPLET)nm -S obj/combined.o | awk '/ T tb_pk_/{print}'
"""
    build(sys.argv[1])
