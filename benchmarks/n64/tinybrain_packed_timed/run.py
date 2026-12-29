"""Build a separate timed USB reader of .388. No kernel source changes."""
import importlib.util
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
BASE = HERE.parent/"tinybrain_packed_kernels"
REV = "ad3d6eb136c50e022886c87d338544b0dad89297"
NAME = "tinybrain_packed_timed"
BUILD = "/Volumes/NVM/T64-build/tinybrain-packed-timed-20261228"
END = "TBPT,END,cases=18,runs=5,bad=0,drain=1"
OVERLAP = "--overlap" in sys.argv
WAITS = "--waits" in sys.argv
if WAITS:
    import waits
    if OVERLAP:
        raise ValueError("choose one fixture")
    NAME = "tinybrain_packed_waits"
    BUILD = "/Volumes/NVM/T64-build/tinybrain-packed-waits-20261228"
    END = "TBWS,END,cases=18,runs=5,bad=0,drain=1"
if OVERLAP:
    NAME = "tinybrain_packed_overlap"
    BUILD = "/Volumes/NVM/T64-build/tinybrain-packed-overlap-20261228"
    END = "TBPO,END,cases=18,runs=4,bad=0,drain=1"


def donor():
    for f in ("run.py", "Makefile", "check.c", "check_q8.inc", "packed_kernels.c",
              "packed_kernels.h", "embed.S"):
        if subprocess.check_output(["git", "show", f"{REV}:benchmarks/n64/{BASE.name}/{f}"],
                                   cwd=HERE) != (BASE/f).read_bytes():
            raise ValueError("use the .388 source for "+f)
    spec = importlib.util.spec_from_file_location("packed_donor", BASE/"run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def replace(src, old, new):
    if src.count(old) != 1:
        raise ValueError(old)
    return src.replace(old, new)


def guest(base):
    src = base.source(BASE/"check.c")
    at = src.index("static unsigned run_case(")
    timing = (HERE/"timed.inc").read_text()
    if OVERLAP:
        timing = timing[:timing.index("static bool timed_project(")]
        timing = ("static void emit_pairs(void);\n" + replace(
            timing, "    if (bad)\n", "    emit_pairs();\n    if (bad)\n")
            + (HERE/"overlap.inc").read_text())
    src = src[:at]+timing+"\n"+src[at:]
    src = replace(src, "tb_pk_prepare(&prepared, format, inputs[0], 256 * p.slabs)",
                  "timed_prepare(format, inputs[0], 256 * p.slabs)")
    src = replace(src, "project(&sp, &prepared, packet, bytes, rows, result.output)",
                  "timed_project(project, packet, bytes, rows)")
    src = replace(src, "bad += raw_errors + (audit_tiles != tile_count(p));", "")
    src = replace(src, "if (!tb_pk_prepare(&prepared, format, value_vector, COLS))",
                  "if (!timed_prepare(format, value_vector, COLS))")
    src = replace(src, "if (!tb_pk_project(&sp, &prepared, base, PAYLOAD, ROWS, result.output))",
                  "if (!timed_project(tb_pk_project, base, PAYLOAD, ROWS))")
    src = replace(src, "bad += raw_errors + (audit_tiles != 24);", "")
    src = replace(src, 'debugf("TBPK,Q8,a=%u,bands=2,bad=%u\\n", limit == 2047 ? 12u : 8u, bad);', "")
    src = replace(src, 't64_status_init("tinybrain_packed_kernels", "tbpkq8");',
                  't64_status_init("tinybrain_packed_timed", "tbpt28");')
    src = replace(src, "    debug_init_isviewer();", """    debug_init_isviewer();
    debug_init_usblog();
    t64_status_update(&(t64_status_data){.phase="Packed timed"});
    *SP_STATUS=SP_WSTATUS_SET_HALT|SP_WSTATUS_CLEAR_INTR;
    boot_tuple=timing_tuple();
    if (sc64aux_ready() && boot_tuple!=0x03071240u) finish_guest(1);""")
    src = replace(src, "    cases += 3;", """    cases += 3;
    errors += run_case(head104, TB_PK_Q6_HALF, tb_pk_project_q6_strip);
    errors += run_case(tail72, TB_PK_Q6_FIXED, tb_pk_project);
    errors += run_case(tail72, TB_PK_Q6_FIXED, tb_pk_project_q6_strip);
    cases += 3;""")
    src = src[:src.index("    errors += !tb_pk_drain(&sp);")] + """
    finish_guest(errors+(cases!=TIMED_CASES));
}
"""
    if OVERLAP:
        return (src.replace("TBPT,", "TBPO,").replace("tbpt28", "tbpo28")
                .replace("runs=5,bad=", "runs=4,bad=").replace("tinybrain_packed_timed", NAME)
                .replace("Packed timed", "Packed overlap"))
    return waits.guest(src) if WAITS else src


def swiglu_rules(base):
    spec = importlib.util.spec_from_file_location("timing_rules", BASE/"run_attention.py")
    att = importlib.util.module_from_spec(spec)
    previous = sys.modules.get("run")
    sys.modules["run"] = base
    try:
        spec.loader.exec_module(att)
    finally:
        if previous is None:
            del sys.modules["run"]
        else:
            sys.modules["run"] = previous
    return att.RULES.replace("attention", "swiglu")


def build(base, *, attention=None, swiglu=False):
    base.mac("/Volumes/NVM/T64-build", "mkdir", "-p", BUILD+"/obj")
    base.mac(BUILD, "test", "!", "-e", NAME+".z64")
    rules = ((BASE/"Makefile").read_text().replace(BASE.name, NAME)
             .replace("T64 Packed Kernels", "T64 Packed Overlap" if OVERLAP else "T64 Packed Timed"))

    if attention:
        rules = rules.replace("T64 Packed Timed", "T64 Packed Attention") + attention.RULES
    if swiglu:
        rules += swiglu_rules(base)

    def make(target, data=""):
        base.mac(BUILD, "bash", "-ec",
                 'export TMPDIR="$PWD/obj"; export PATH="$2/bin:$PATH"; '
                 'make -B -f <(printf "%s\\n" "$1") "N64_INST=$2" "$3"',
                 "timed", rules, base.SDK, target, data=data)

    embed = (BASE/"embed.S").read_text()
    if attention:
        make("attention", (BASE/"attention.S").read_text())
        embed += '\n#define TB_PK_ATT_BIN "obj/attention.bin"\n' + (BASE/"attention_embed.S").read_text()
    kernels = base.source(BASE/("attention.c" if attention else "packed_kernels.c"))
    if swiglu:
        make("swiglu", (BASE/"swiglu.S").read_text())
        embed += '\n#define TB_PK_SW_BIN "obj/swiglu.bin"\n' + (BASE/"swiglu_embed.S").read_text()
        kernels = "#define TB_PK_SW_CLOCK\n" + base.source(BASE/"swiglu.c")
    make("kernels", waits.observe(kernels) if WAITS else kernels)
    make("check", "#define TB_PK_N64_CHECK\n"+guest(base))
    make("embed", embed)
    for target, name in (("sc64aux", "sc64aux.c"), ("crash_recovery", "crash_recovery.c"),
                         ("status", "common/t64_status.c")):
        make(target, subprocess.check_output(
            [sys.executable, "-B", "emit.py", "sdk/"+name],
            cwd=BASE.parent/"sol5_submit_v1", text=True))
    make(NAME+".z64")
    make("audit")
    base.mac(BUILD, f"chmod a-w {NAME}.z64 obj/{NAME}.elf && wc -c {NAME}.z64 && zhash obj/{NAME}.elf")


def ares(base):
    script = (base.donor("v6_k3_stripe/ares.sh")
              .replace("/Volumes/NVM/T64-build/v6-k3-stripe-20261228", BUILD)
              .replace("v6_k3_stripe", NAME)
              .replace("V6KV,END,mode=fallback,cases=12,errors=0,restored=1", END)
              .replace("V6KV,", END[:5]))
    subprocess.run(["bash", "-ec", script], check=True)


if __name__ == "__main__":
    {"build":build, "ares":ares, "guest":lambda b:print(guest(b))}[sys.argv[1]](donor())
