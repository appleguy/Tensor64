"""TBPD: build Q6 HALF ROM packets and a dependent PI -> SP reader."""
import subprocess
import sys

import run as timed

HERE, BASE = timed.HERE, timed.BASE
NAME = "tinybrain_packed_dependent"
BUILD = "/Volumes/NVM/T64-build/tinybrain-packed-dependent-r2-20261228"
END = "TBPD,END,cases=4,runs=4,bad=0,drain=1"


def fixture(base, host):
    src = base.source(BASE/"check.c")
    # Offset only synthetic weight generation, in both native and oracle.
    src = timed.replace(src, "static unsigned code(shape", "static unsigned band;\nstatic unsigned code(shape")
    src = timed.replace(src, "    unsigned limit = p.q6 ? 63 : 15;",
                        "    r += 104*band;\n    unsigned limit = p.q6 ? 63 : 15;")
    src = src[:src.index("void tb_pk_audit_tile(")] + """
static shape descriptor(unsigned i)
{
    return (shape){"head", i==3 ? 72 : 104, 3, 1, true};
}
static const uint8_t *produce(unsigned i)
{
    shape p=descriptor(i);
    band=i;
    make_fixture(p);
    repack(p);
    return trailers(p,TB_PK_Q6_HALF);
}
"""
    if host:
        return src + """
int main(void)
{
    for (unsigned i=0;i<4;++i) {
        unsigned n=descriptor(i).rows*630;
        if (fwrite(produce(i),1,n,stdout)!=n) return 1;
    }
    return fflush(stdout)!=0;
}
"""
    checks = base.source(BASE/"check.c")
    begin = checks.index("        for (unsigned row = 0; row < p.rows; ++row)", checks.index("static unsigned run_case("))
    fold = checks[begin:checks.index("\n    }\n    for (unsigned j", begin)]
    timing = (HERE/"timed.inc").read_text()
    count = timing[timing.index("static inline unsigned tbpt_count"):timing.index("static void finish_guest")]
    finish = timing[timing.index("static void finish_guest"):timing.index("    for (unsigned i=0;i<used;")]
    finish += "    emit();\n"+timing[timing.index("    if (bad)\n"):timing.index("static bool timed_prepare")]
    finish = (finish.replace("    unsigned final=timing_tuple();", "    restore_pi();\n    unsigned final=timing_tuple();")
              .replace("TBPT,", "TBPD,").replace("tbpt28", "tbpd28")
              .replace("cases=18,runs=5", "cases=4,runs=4"))
    return "#define TB_PK_N64_CHECK\n"+src+count+(HERE/"dependent.inc").read_text().replace(
        "/* FOLD */", fold).replace("/* FINISH */",finish)


def build(base):
    base.mac("/Volumes/NVM/T64-build", "mkdir", "-p", BUILD+"/obj")
    base.mac(BUILD, "test", "!", "-e", NAME+".z64")
    base.mac(BUILD, 'export TMPDIR="$PWD/obj"; clang -std=c11 -O2 -x c - -o obj/producer && '
             './obj/producer >obj/packets.bin && test "$(wc -c <obj/packets.bin)" -eq 241920 && '
             'zhash obj/packets.bin', data=fixture(base, True))
    rules = ((BASE/"Makefile").read_text().replace(BASE.name, NAME)
             .replace("T64 Packed Kernels", "T64 Packed Dependent"))
    rules = timed.replace(rules, NAME+".z64: obj/"+NAME+".elf\n", NAME+".z64: obj/"+NAME+""".elf
	$(N64_SYM) $< $<.sym
	$(N64_OBJCOPY) --strip-all $< $<.stripped
	$(N64_ELFCOMPRESS) -o obj -c $(N64_ROM_ELFCOMPRESS) $<.stripped
	$(N64_TOOL) $(N64_TOOLFLAGS) --toc --output $@ --align 256 $<.stripped --align 8 $<.sym --align 524288 obj/packets.bin
	dd if=$@ bs=384 skip=1376 count=630 2>/dev/null | cmp obj/packets.bin -
""")

    def make(target, data=""):
        base.mac(BUILD, "bash", "-ec",
                 'export TMPDIR="$PWD/obj"; export PATH="$2/bin:$PATH"; '
                 'make -B -f <(printf "%s\\n" "$1") "N64_INST=$2" "$3"',
                 "dependent", rules, base.SDK, target, data=data)

    make("kernels", base.source(BASE/"packed_kernels.c"))
    make("check", fixture(base, False))
    make("embed", (BASE/"embed.S").read_text())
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
              .replace("V6KV,", "TBPD,"))
    subprocess.run(["bash", "-ec", script], check=True)


if __name__ == "__main__":
    {"build":build, "ares":ares, "guest":lambda b:print(fixture(b, False))}[sys.argv[1]](timed.donor())
