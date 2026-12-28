"""Build against the sealed .292 source and the accepted Image C profile helper."""
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
N64 = HERE.parent
PIN = "/Volumes/NVM/T64-build/tinybrain-stage-fast-20261228"
ROM = "tinybrain_stage_fast.z64"
BASE = "06007f1a6ecf5e3454788372832817dad47a3098"
PROFILE = "b0bfe570b6ec468a30a1aa97aa1a33159269a9ef"
BUILDER = "f8fc23e78fcdcc7fdcb4f8e821d968d8b6d22d71"


def blob(rev, path):
    return subprocess.check_output(["git", "show", f"{rev}:benchmarks/n64/{path}"],
                                   cwd=HERE, text=True)


def once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Unexpected pinned fragment {old!r}")
    return source.replace(old, new)


def plan():
    source = blob(BASE, "tinybrain_stage/plan.h")
    for old, new in (
        ("PAIRS=4, CASES=24", "PAIRS=2, CASES=90"),
        ("{204,158,25}", "{1,2,5,8,13,14,20,25,38,143,157,158,203,204,205}"),
        ('"dssdsdds"', '"dsffsd"'),
        ("(id%8)/2", "(id%6)/3"),
        ("sizes[id/8]", "sizes[id/6]"),
        ("arms[id%8]", "arms[id%6]"),
        ("n<sizes[0]", "n<sizes[sizeof sizes/sizeof sizes[0]-1]"),
    ):
        source = once(source, old, new)
    # Keep the .292 poison search in the same second half of the approved extent.
    return source


def guest():
    source = blob(BASE, "tinybrain_stage/main.c")
    profile = blob(PROFILE, "rsp_weight_format_bench/q8_pi_pipe_mode6.inc")
    # Replace the donor's optional trace-based probe. The timing/arming helper
    # is used unchanged and the separately registered Image C is a prerequisite.
    profile = profile[:profile.index("static const char *pipe_profile_mode(void)")]
    profile = once(profile, '#include "../common/t64_pi_profile.h"',
                   '#include "common/t64_pi_profile.h"')
    source = once(source, '#include "plan.h"', plan())
    for old, new in (
        ('"T64 SD Stage"', '"T64 SD Stage FAST"'),
        ("static __attribute__((noinline,noclone)) bool staged(",
         "#define count_read count\n" + profile + "\n" + (HERE/"profile.inc").read_text() +
         "\nstatic __attribute__((noinline,noclone)) bool staged("),
        ("struct request r, struct stamps *t)", "struct request r, struct stamps *t, fast_stamps *fast)"),
        ("""    dma_read_raw_async(target.data,CART,bytes);
    t->pi=count();
    dma_wait();
    const bool pi_ok=!(io_read(PI_STATUS_ADDR)&4);
    t->join=count();""",
         """    const bool pi_ok=r.arm=='f' ? fast_transfer(target.data,bytes,fast,t) :
        staged_pi(target.data,bytes,t);"""),
        ("struct stamps t={0};", "struct stamps t={0};\n    fast_stamps fast={0};"),
        ("staged(r,&t)", "staged(r,&t,&fast)"),
        ("r.arm=='s' ? bytes : 0", "r.arm!='d' ? bytes : 0"),
        ("if (r.id%2)", "if (r.id%3)"),
        ("if (r.arm=='s')", "if (r.arm!='d')"),
        ('    debugf("T64STG,CHECK,', '    if (r.arm==\'f\')\n        print_fast(r.id,&fast);\n    debugf("T64STG,CHECK,'),
        ('build=%s,schema=1,', 'build=%s,schema=2,'),
        ("        cart_ready=usb && initialize_cart();",
         "        cart_ready=image && usb && initialize_cart();"),
        ("    unsigned cases=0,errors=0;", "    const bool image=identify_fast(sc);\n    unsigned cases=0,errors=0;"),
        ('            failure="cart";', '            failure=image ? "cart" : "profile";'),
        ("    const bool restored=config_ok && pi_profile()==boot && release!=1;",
         """    uint32_t raw;
    const bool restored=config_ok && pi_profile()==boot && release!=1 &&
        (!sc || (image && fast_off(&raw)));"""),
        ('debugf("T64STG,FALLBACK,n=3,', 'debugf("T64STG,FALLBACK,n=15,'),
    ):
        source = once(source, old, new)
    return source.replace("T64STG,", "T64STF,")


def build():
    scope = {"__name__": "stage_fast_build", "__file__": __file__}
    exec(blob(BUILDER, "tinybrain_inventory/build.py"), scope)
    original_source = scope["source"]
    scope.update(PIN=PIN, ROM=ROM)
    del scope["UNITS"]["inventory"]

    def expand_guest():
        def include(match):
            return original_source(N64/match[1])
        return re.sub(r'^#include "([^"]+)"$', include, guest(), flags=re.M)

    def source(path):
        return expand_guest() if path == HERE/"main.c" else original_source(path)

    scope["source"] = source
    if sys.argv[1] == "host":
        subprocess.run(["fleet-ssh","-C","/Volumes/NVM/T64-build","mac.local",
                        "mkdir","-p",f"{PIN}/obj"],check=True)
        scope["make"]("host", content=plan()+(HERE/"test_stage_fast.c").read_text())
    elif sys.argv[1] == "rom":
        scope["run"]()
    else:
        raise ValueError(sys.argv[1])


if __name__ == "__main__":
    build()
