"""TBVF. Reuse the unchanged TBWS observer and packed V control in one link."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tinybrain_packed_timed"))
import run as timed
import waits

base = timed.donor()
source = base.source
edit = timed.replace
BUILD = "/Volumes/NVM/T64-build/tinybrain-packed-value-fold-lane-20261229"
NAME = "tinybrain_packed_value_fold"
PLAN = "cffcfccf"
END = "TBVF,END,cases=16,runs=5,bad=0,drain=1"
original_guest = timed.guest


def kernel_source(src, matched=False):
    """Apply to expanded packed_kernels.c. No switch in the opt-in implementation."""
    marker = "static bool project_q8("
    head, rest = src.split(marker)
    if rest.count("fold_q8(") != 2:
        raise ValueError("expected prior-return and terminal folds")
    header = (HERE / "value_fold.h").read_text()
    if matched:
        header += """
unsigned tbvf_fast;
#define fold_q8(...) do { if (tbvf_fast) tb_pk_value_fold(__VA_ARGS__); \\
                          else fold_q8(__VA_ARGS__); } while (0)
"""
    else:
        head = head[:head.index("static void fold_q8(")] + head[head.index(
            "#ifdef TB_PK_HOST_TEST\nstatic void model_q8("):]
        rest = rest.replace("fold_q8(", "tb_pk_value_fold(")
    return head + header + "\n" + marker + rest


def fixture(src):
    # First packet keeps every donor corner. Second is all finite normal
    # scales with both signs, so branch-heavy subnormal handling cannot
    # account for the regular-case comparison.
    return edit(src, "            block[0] = h & 255;", """            if (band)
                h = (uint16_t)(((r ^ g) & 1) << 15 | (0x1400 + (r*977 + g*83) % 0x1800));
            block[0] = h & 255;""")


def host():
    base.BUILD = BUILD
    base.mac("/Volumes/NVM/T64-build", "mkdir", "-p", BUILD + "/obj")
    checks = fixture(source(HERE / "check.c"))
    checks = edit(checks, "int main(void)", (HERE / "check_value_fold.inc").read_text() +
                  "\nint main(void)")
    checks = edit(checks, "    unsigned errors = 0, cases = 0;", """
    unsigned errors = verify_value_fold(), cases = 0;
    for (unsigned i=0; i<2; ++i) {
        tbvf_fast=i;
        errors+=check_q8(TB_PK_Q8_A12);
        errors+=!tb_pk_drain(&sp);
    }""")
    base.make("host", "#define TB_PK_HOST_TEST\n#define TB_PK_AUDIT\n#define reduce reduce_kernel\n"
              + kernel_source(source(HERE / "packed_kernels.c"), True)
              + "\n#undef reduce\n" + checks)


def guest(module):
    src = fixture(original_guest(module))
    src = src.replace("TBWS,", "TBVF,").replace("tbws28", "tbvf29")
    src = src.replace("tinybrain_packed_waits", NAME).replace("Packed waits", "V fold")
    src = src.replace("TIMED_CASES=18", "TIMED_CASES=16").replace("END,cases=18", "END,cases=16")
    src = edit(src, '"mfc0 %0,$9"', r'".set push\n.set noreorder\nmfc0 %0,$9\nnop\nnop\nnop\nnop\n.set pop"')
    # Retain every TBWS wait, prep and project bracket. A pair of
    # bands shares a preparation. Charge a separate ownership drain.
    src = edit(src, "static unsigned used, prep_time, boot_tuple;", """
static unsigned used, prep_time, boot_tuple, drain_ticks[8];
extern unsigned tbvf_fast;
static const char plan[] = "@PLAN@";""".replace("@PLAN@", PLAN))
    src = edit(src, "    for (unsigned j=0;j<used;++j) report_waits(j);", """
    for (unsigned j=0;j<used/2;++j)
        debugf("TBVF,PAIR,k=%u,arm=%c,drain=%u\\n",j,plan[j],drain_ticks[j]);
    for (unsigned j=0;j<used;++j) report_waits(j);""")
    start = src.index("    unsigned errors = 0, cases = 0;")
    return src[:start] + """
    (void)run_case;
    (void)shapes;
    for (unsigned i=0;i<sizeof plan-1;++i) {
        tbvf_fast=plan[i]=='f';
        if (check_q8(TB_PK_Q8_A12)) finish_guest(1);
        const unsigned stamp=tbpt_count();
        const bool ok=tb_pk_drain(&sp);
        drain_ticks[i]=tbpt_count()-stamp;
        if (!ok || sp.failed || sp.loaded) finish_guest(1);
    }
    finish_guest(0);
}
"""


def expanded(path):
    src = source(path)
    return kernel_source(src, True) if path == HERE/"packed_kernels.c" else src


def main(mode):
    timed.BUILD, timed.NAME, timed.END = BUILD, NAME, END
    if mode == "host":
        host()
    elif mode == "build":
        timed.WAITS, timed.waits, timed.guest = True, waits, guest
        base.source = expanded
        timed.build(base)
    elif mode == "lean":
        # Same compiler and flags, no wait observers or A/B selector.
        base.mac(BUILD, "bash", "-ec",
                 'export TMPDIR="$PWD/obj" PATH="$2/bin:$PATH"; '
                 'make -f <(printf "%s\\n" "$1") "N64_INST=$2" kernels; '
                 'mips64-elf-nm -S obj/value_only.o | awk "/tb_pk_value|tbvf_fast|fold_q8/"',
                 "lean", (HERE / "Makefile").read_text().replace("obj/kernels.o", "obj/value_only.o"),
                 base.SDK, data=kernel_source(source(HERE / "packed_kernels.c")))
    elif mode == "ares":
        timed.ares(base)
    else:
        raise ValueError(mode)


if __name__ == "__main__":
    main(sys.argv[1])
