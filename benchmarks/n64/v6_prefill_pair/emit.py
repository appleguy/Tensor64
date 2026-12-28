"""Build the paired prompt fixture using accepted V6 consumer source streams."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SOURCE = "9c5c6bfc56e4152b3b6effd525565f8f086c9d67"
STREAM = "3b199b971ffd6a2e25cef732400bac8a380ecebc"


def blob(commit, bench, name):
    return subprocess.check_output(
        ["git", "cat-file", "blob", f"{commit}:benchmarks/n64/{bench}/{name}"],
        cwd=HERE, text=True,
    )


def source(name):
    return blob(SOURCE, "v6_consumer_v1", name)


def local(name):
    return (HERE / name).read_text()


def replace(s, old, new):
    if s.count(old) != 1:
        raise ValueError(f"expected one donor match for {old!r}")
    return s.replace(old, new)


def guest():
    src = source("consumer.c").split("typedef struct { unsigned in, launch,", 1)[0]
    src = "\n".join(line for line in src.splitlines() if not line.startswith('#include "sdk/'))
    src = replace(src, '{"gup4",64,3,2,false}, {"dn4",64,2,1,false},\n    '
                       '{"dn6",64,2,1,true}, {"head6",128,3,1,true},',
                  '{"gate4",64,3,1,false}, {"up4",64,3,1,false}, {"dn4",64,2,1,false},')
    src = replace(src, "static _Alignas(16) act4 acts4[MAX_SLABS];", """
static unsigned fixture_row, fixture_kind;
static _Alignas(16) act4 act_rows[2][MAX_SLABS];
#define acts4 (act_rows[fixture_row])
""")
    src = replace(src, """static _Alignas(16) slot returned[MAX_TILES];
static float inputs[MAX_SLABS][K], alpha[MAX_SLABS];
static float actual[MAX_ROWS], expected[MAX_ROWS];
static int32_t oracle[MAX_TILES][2][LANES];""", """
static _Alignas(16) slot returned_rows[2][MAX_TILES];
static float inputs[MAX_SLABS][K], alpha_rows[2][MAX_SLABS];
static float actual_rows[2][MAX_ROWS], expected_rows[2][MAX_ROWS];
static int32_t oracle_rows[2][MAX_TILES][2][LANES];
#define returned (returned_rows[fixture_row])
#define alpha (alpha_rows[fixture_row])
#define actual (actual_rows[fixture_row])
#define expected (expected_rows[fixture_row])
#define oracle (oracle_rows[fixture_row])
""")
    src = replace(src, "    x ^= x >> 16;",
                  "    x ^= (salt ? fixture_kind : fixture_row) * 0x7f4a7c15u;\n    x ^= x >> 16;")
    src = replace(src, "s == 1 ? -1.0f : 1.0f", "((s == 1) != fixture_row) ? -1.0f : 1.0f")
    src = replace(src, "s == 1 ? 127.0f : -127.0f", "((s == 1) != fixture_row) ? 127.0f : -127.0f")
    begin = src.index("static void __attribute__((noinline)) reduce6(")
    end = src.index("typedef struct { unsigned raw,", begin)
    src = src[:begin] + src[end:]
    src = replace(src, "#ifndef N64\n", local("plan.inc") + local("fixture.inc") + "\n#ifndef N64\n")
    begin = src.index("int main(void)")
    end = src.index("#else\n#include <libdragon.h>", begin)
    src = src[:begin] + local("host.inc") + src[end:]
    src = src.split("static _Alignas(16) const uint16_t q6_const", 1)[0]
    stream = blob(STREAM, "v6_consumer_stream", "guest.inc").split(
        "static __attribute__((noinline)) void wait_slow", 1
    )[0]
    return src + stream.replace("V6S,", "V6M,").replace("v6_stream_", "v6_pair_") + local("guest.inc")


name = sys.argv[1]
if name == "guest":
    result = guest()
elif name == "rules":
    result = source("Makefile").replace("v6_consumer_v1", "v6_prefill_pair")
    result = replace(result, "T64 V6 Consumer", "T64 V6 Prefill Pair")
elif name == "driver":
    result = source("build.sh").replace("v6-consumer-v1-20261227", "v6-prefill-pair-20261227")
    result = result.replace("v6_consumer_v1", "v6_prefill_pair")
    result = replace(result, 'rules=$(<Makefile)', 'rules=$(python3 -B emit.py rules)')
    result = replace(result, 'build host <consumer.c', 'python3 -B emit.py guest | build host')
    result = replace(result, """sed '/^#include "sdk\\//d' consumer.c""", 'python3 -B emit.py guest')
    result = replace(result, 'build q6 <"$layout/tile/rsp_q6_tile.S"\n', '')
    result = replace(result, 'build embed <embed.S', 'python3 -B emit.py embed.S | build embed')
elif name == "embed.S":
    result = """
.section .rodata
.balign 16
.global q4_start,q4_end
q4_start: .incbin "obj/q4.bin"
q4_end:
"""
else:
    raise ValueError(name)
sys.stdout.write(result)
