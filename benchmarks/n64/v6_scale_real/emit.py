"""Extend the accepted fixture via read-only Git blob streams."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
DONOR = "9c5c6bfc56e4152b3b6effd525565f8f086c9d67"
STREAM = "3b199b971ffd6a2e25cef732400bac8a380ecebc"


def pinned(commit, bench, name):
    return subprocess.check_output(
        ["git", "cat-file", "blob", f"{commit}:benchmarks/n64/{bench}/{name}"],
        cwd=HERE, text=True
    )


def donor(name):
    return pinned(DONOR, "v6_consumer_v1", name)


def local(name):
    return (HERE / name).read_text()


def replace(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"expected one donor match for {old!r}")
    return source.replace(old, new)


def guest():
    src, _ = donor("consumer.c").split("typedef struct { unsigned in, launch,", 1)
    src = "\n".join(line for line in src.splitlines() if not line.startswith('#include "sdk/'))
    src = replace(src, '{"gup4",64,3,2,false}, {"dn4",64,2,1,false},\n    ', '')
    src = replace(src, '{"head6",128,3,1,true}', '{"head6",104,3,1,true}')
    src = replace(src, next(line for line in src.splitlines() if line.startswith("static uint16_t outer(")),
                  local("fixture.inc"))
    src = replace(src, "dw = half(outer(r,s))", "dw = ieee_reference(outer(r,s))")
    begin = src.index("static void __attribute__((noinline)) reduce4(")
    end = src.index("typedef struct { unsigned raw,", begin)
    old_reduce6 = src[src.index("static void __attribute__((noinline)) reduce6(", begin):
                      src.index("static void reduce(shape", begin)]
    src = src[:begin] + old_reduce6 + local("reducer.inc") + src[end:]
    begin = src.index("int main(void)")
    end = src.index("#else\n#include <libdragon.h>", begin)
    src = src[:begin] + local("host.inc") + src[end:]
    stream = pinned(STREAM, "v6_consumer_stream", "guest.inc").split("int main(void)", 1)[0]
    stream = stream.replace("v6_stream_", "v6_scale_").replace("V6S,", "V6Q,")
    stream = stream.replace("ROW_TILES", "tile_rows(p)")
    stream = stream.replace("act_bank(", "act_bank(p,")
    stream = replace(stream, "packed.q4[next].bytes", "weight_ptr(p,next)")
    header = (HERE.parent / "common/t64_q6_scale.h").read_text()
    return header + src + "\n" + local("layout.inc") + stream + local("driver.inc")


if sys.argv[1] == "guest":
    output = guest()
elif sys.argv[1] == "header-test":
    test = (HERE.parent / "common/test_t64_q6_scale.c").read_text()
    output = (HERE.parent / "common/t64_q6_scale.h").read_text() + test.split("\n", 1)[1]
elif sys.argv[1] == "rules":
    output = donor("Makefile").replace("v6_consumer_v1", "v6_scale_real")
    output = replace(output, "T64 V6 Consumer", "T64 V6 Q6 Scale")
    output += """
header-test:
	cc -std=c11 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined \
	    -fno-sanitize-recover=all -fno-fast-math -ffp-contract=off -x c - -o obj/q6_scale_host
	obj/q6_scale_host >scale-host.log
	cat scale-host.log
"""
elif sys.argv[1] == "driver":
    output = donor("build.sh").replace("v6-consumer-v1-20261227", "v6-scale-real-signed-20261227")
    output = output.replace("v6_consumer_v1", "v6_scale_real")
    output = replace(output, 'rules=$(<Makefile)', 'rules=$(python3 -B emit.py rules)')
    output = replace(output, 'build host <consumer.c',
                     'python3 -B emit.py header-test | build header-test\npython3 -B emit.py guest | build host')
    output = replace(output, """sed '/^#include "sdk\\//d' consumer.c""", 'python3 -B emit.py guest')
    output = replace(output, 'build q4 <"$layout/affine/rsp_affine.S"\n', '')
    output = replace(output, 'build embed <embed.S', 'python3 -B emit.py embed.S | build embed')
elif sys.argv[1] == "embed.S":
    output = """
.section .rodata
.balign 16
.global q6_start,q6_end
q6_start: .incbin "obj/q6.bin"
q6_end:
"""
else:
    raise ValueError(sys.argv[1])
sys.stdout.write(output)
