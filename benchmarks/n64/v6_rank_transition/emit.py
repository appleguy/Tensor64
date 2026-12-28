"""Stream immutable V6C arithmetic and V6HL PI profile support into V6RT."""
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
CONSUMER = "9c5c6bfc56e4152b3b6effd525565f8f086c9d67"
LANDING = "1684bced033fa4867c23a0c35a834bd26b789c40"
SPECIALISTS = HERE.parents[3] / "codesign/l1-20261211/cycle-12b-20261212/specialists"
TABLE = (SPECIALISTS / "image-c-sd-overlap-20261226"
         / "console-cycle-20261227/search/c128/resource-limits"
         / "consumer/expert/native/rank-order/table.json")
Q4 = SPECIALISTS / "v6-weight-c128-20261227/layout/affine/rsp_affine.S"


def pinned(ref, path):
    return subprocess.check_output(
        ["git", "cat-file", "blob", f"{ref}:benchmarks/n64/{path}"],
        cwd=HERE, text=True)


def landing(kind):
    donor = HERE.parent / "v6_hint_landing"
    if (donor / "emit.py").read_text() != pinned(LANDING, "v6_hint_landing/emit.py"):
        raise ValueError("V6HL emitter differs from its pin")
    return subprocess.check_output(
        [sys.executable, "-B", "emit.py", kind], cwd=donor, text=True)


def read_source(name):
    return f'\n#line 1 "{name}"\n' + (HERE / name).read_text()


def checked_text(path, digest):
    actual = subprocess.check_output(["zhash", str(path)], text=True).split()[0]
    if actual != digest:
        raise ValueError(f"changed input {path}")
    return path.read_text()


def table():
    entries = json.loads(checked_text(
        TABLE, "61c4cd48d8a5c6f9179aac26f04f26d613995748fb781df0c03d210d71b6abb3"))["entries"]["288"]
    if len(entries) != 625 or entries[619] != 180 or any(
        sorted((x >> (2*i)) & 3 for i in range(4)) != [0, 1, 2, 3] for x in entries
    ):
        raise ValueError("unexpected .65 dn4 table")
    return "\nstatic const uint8_t depth_table[625] = {" + ", ".join(map(str, entries)) + "};\n"


def core():
    src = pinned(CONSUMER, "v6_consumer_v1/consumer.c")
    src = src[:src.index("static void poison(")]
    src = src.replace('{"gup4",64,3,2,false}', '{"gate4",64,3,1,false}')
    src = src.replace("static uint32_t pattern", "static unsigned fixture_seed;\n\nstatic uint32_t pattern")
    return src.replace("^ salt;", "^ salt ^ (fixture_seed * 0x1b873593u);")


def profile():
    src = landing("guest")
    return (src[src.index("#define count_read hint_count"):src.index('#line 1 "carrier.h"')]
            .replace("hint_count", "count")
            .replace("static volatile uint8_t *pi_destination;\n", "")
            .replace("V6HL,", "V6RT,"))


def sp():
    src = pinned(CONSUMER, "v6_consumer_v1/consumer.c")
    return src[src.index("static void sp_dma_wait("):src.index("static void load_setup(")]


def emit(kind):
    if kind == "host":
        return core() + table() + read_source("fixture.inc") + read_source("host.inc")
    if kind == "guest":
        headers = "".join(landing("sdk/" + name) + "\n" for name in
                          ("crash_recovery.h", "common/t64_status.h", "sc64aux.h"))
        return (headers + "#include <libdragon.h>\n#include <rsp.h>\n" + core() + table()
                + read_source("fixture.inc") + read_source("clock.inc")
                + profile() + sp() + read_source("guest.inc"))
    if kind == "q4":
        return checked_text(Q4, "eb3fe4a39be7edbf6bca548b9b0e54108cf3b40c8e8f57694f44b0a77b2ed5eb")
    if kind == "embed":
        return '.section .rodata\n.balign 16\n.globl q4_start,q4_end\nq4_start:\n.incbin "obj/q4.bin"\nq4_end:\n'
    if kind == "rules":
        src = pinned(CONSUMER, "v6_consumer_v1/Makefile").replace(
            "v6_consumer_v1", "v6_rank_transition").replace("T64 V6 Consumer", "T64 V6 Rank Transition")
        return (src.replace("--align 8 $<.sym", "--align 8 $<.sym --align 524288 obj/carrier.bin")
                .replace("-Wextra -Werror", "-Wextra -Werror -Wno-unused-function"))
    return landing(kind)


if __name__ == "__main__":
    sys.stdout.write(emit(sys.argv[1]))
