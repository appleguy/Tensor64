"""Offline activation-preparation fixture. No reader, media or device I/O.

Run host, combined, build, linked, ares and costs in order. The first
two use sanitizers and the production cross compiler respectively. Ares
checks execution only. The Count price model covers IMEM service alone.
"""
import subprocess
import sys

import run_router as runner

base = runner.base
HERE = base.HERE
base.BUILD = "/Volumes/NVM/T64-build/tinybrain-packed-activation-20261228"
runner.RULES = runner.RULES.replace("router", "activation") + """
combined:
\t$(N64_CC) $(N64_CFLAGS) $(FEATURES) -O3 -fno-fast-math -ffp-contract=off -x c -c - -o obj/combined.o
\t$(N64_GCCPREFIX_TRIPLET)nm -S obj/combined.o | awk '/ T tb_pk_/{print}'
"""
FLAGS = "#define TB_PK_AP_CLOCK\n#define TB_PK_AP_AUDIT\n"


def checks():
    src = base.source(HERE / "check.c")
    markers = {
        "static float inputs[MAX_SLABS][K]": "static _Alignas(16) float inputs[MAX_SLABS][K]",
        "static float value_vector[COLS]": "static _Alignas(16) float value_vector[COLS]",
        "!tb_pk_prepare(&prepared, format, value_vector, COLS)":
            "!ap_project_input(&prepared, format, value_vector, COLS)",
        "typedef bool (*project_fn)": base.source(HERE / "check_activation.inc") +
                                     "\ntypedef bool (*project_fn)",
        "!tb_pk_prepare(&prepared, format, inputs[0],": "!ap_project_input(&prepared, format, inputs[0],",
        "unsigned errors = 0, cases = 0;": "unsigned errors = check_activation(), cases = 0;",
        "    errors += !tb_pk_drain(&sp);":
            '    AP_LOG("AP,chain,projections=%u,resident=%u,bad=%u\\n",ap_chains,ap_same,errors);\n'
            '    errors += !tb_pk_drain(&sp);',
    }
    for old, new in markers.items():
        if src.count(old) != 1:
            raise ValueError(old)
        src = src.replace(old, new)
    return src


def linked():
    base.mac(base.BUILD, "python3", "-B", "-", data=r"""
from pathlib import Path
rom = Path("tinybrain_packed_kernels.z64").read_bytes()
syms = {}
for line in Path("cpu.nm").read_text().splitlines():
    fields = line.split()
    name = fields[-1]
    if name.startswith(("tb_pk_", "ap_cmd","ap_test","ap_flags")) or name in ("main","inputs","prepared"):
        syms[name] = int(fields[0],16), int(fields[1],16) if len(fields)==4 else 0
for k in ("q4","q6","strip","q8","ap"):
    start = syms["tb_pk_"+k+"_start"][0]
    size = syms["tb_pk_"+k+"_end"][0] - start
    assert start%16 == 0 and 0 < size <= 2048 and size%8 == 0
    print("image", k, hex(start), size, "IMEM", hex(2048 if k=="ap" else 0))
image = Path("obj/activation.bin").read_bytes()
assert len(image)==size and rom.count(image)==1
for k in ("ap_cmd","ap_flags","ap_test","inputs","prepared"):
    print(k, hex(syms[k][0]), syms[k][1])
    assert syms[k][0] % 16 == 0
assert syms["ap_cmd"][1] == 288 and syms["ap_flags"][1] == 96
code = Path("cpu.lst").read_text().split("<tb_pk_prepare_rsp>:",1)[1].split("\n\n")[0]
lines = code.splitlines()
for i,s in enumerate(lines):
    if 'mfc0' in s:
        assert "c0_count" in s and lines[i+1].strip() == "..."
        assert int(lines[i+2].split(":")[0],16) - int(s.split(":")[0],16) == 20
assert code.count("mfc0") >= 8
print("ROM",len(rom),"prep image occurrences",rom.count(image),"Count reads",code.count("mfc0"))
""")


def costs():
    sys.path.insert(0, str(HERE.parents[2]))
    from codesign.tick_e2e.imem_paging import ImemPageModel

    n = int(subprocess.check_output(
        ["fleet-ssh", "-C", base.BUILD, "mac.local", "stat", "-f", "%z", "obj/activation.bin"],
        text=True))
    assert 0 < n <= 2048 and n % 8 == 0
    model = ImemPageModel().halted
    lo, hi = model.interval_ticks(n)
    print(f"SIM,halted_imem_bytes={n},count={model.predict_ticks(n):.3f},"
          f"lo={lo:.3f},hi={hi:.3f},loads_per_sp_call=1")
    for fmt, stride in (("q4", 528), ("q6", 288), ("q8", 512)):
        for width in ((768,) if fmt == "q8" else (512, 768)):
            data = width*4 + width//256*stride + (288+96 if fmt == "q8" else 96)
            print(f"DMA,fmt={fmt},cols={width},data={data},including_imem={data+n}")


def build(mode):
    if mode == "costs":
        return costs()
    if mode == "ares":
        return base.ares()
    if mode == "linked":
        return linked()
    if mode not in ("host", "build", "combined"):
        raise ValueError(mode)
    base.mac("/Volumes/NVM/T64-build", "mkdir", "-p", base.BUILD + "/obj")
    kernel = base.source(HERE / "activation.c")
    if mode == "combined":
        return runner.make_extra("combined", "#define TB_PK_AP_WITH_ROUTER\n"
                                 "#define TB_PK_RT_WITH_SWIGLU\n#define TB_PK_SW_WITH_ATTENTION\n" + kernel)
    kernel = "#define TB_PK_AUDIT\n" + FLAGS + kernel
    if mode == "host":
        return base.make("host", "#define TB_PK_HOST_TEST\n#define reduce reduce_kernel\n"
                         + kernel + "\n#undef reduce\n" + checks())
    runner.make_extra("activation", (HERE / "activation.S").read_text())
    base.make("kernels", kernel)
    base.make("check", "#define TB_PK_N64_CHECK\n" + FLAGS + checks())
    base.make("embed", (HERE / "embed.S").read_text() +
              '\n#define TB_PK_AP_BIN "obj/activation.bin"\n' +
              (HERE / "activation_embed.S").read_text())
    for target, name in (("sc64aux", "sc64aux.c"), ("crash_recovery", "crash_recovery.c"),
                         ("status", "common/t64_status.c")):
        base.make(target, subprocess.check_output(
            [sys.executable, "-B", "emit.py", "sdk/" + name],
            cwd=HERE.parent / "sol5_submit_v1", text=True))
    base.make(base.ROM)
    base.make("audit")


if __name__ == "__main__":
    build(sys.argv[1])
