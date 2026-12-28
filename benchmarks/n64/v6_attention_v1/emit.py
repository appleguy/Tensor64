"""Stream the pinned TinyBrain oracle, guest and SOL5 support to the build."""
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
TB = "4e7a9e08d85ace709b7a57ffdfe506cb3453a83b"
SOL = "590a13ace22c82a99bb2b19b6d544cd47d4147d2"
PREFIX = "benchmarks/n64/"


def pinned(ref, name):
    return subprocess.check_output(
        ["git", "cat-file", "blob", f"{ref}:{PREFIX}{name}"], cwd=HERE, text=True
    )


def oracle():
    source = pinned(TB, "tinybrain/tinybrain.c")
    convert = source[source.index("static float from_bits("):source.index("static float from_half(")]
    convert = convert[:convert.index("static uint32_t bits_of(")]
    convert += source[source.index("static float from_half("):source.index("/* Round to nearest")]
    softmax = source[source.index("static void softmax("):source.index("static void attend(")]
    attend = source[source.index("static void attend("):source.index("static int attention(")]
    tail = attend[attend.index("    for (int h = 0; h < HEADS; ++h) {"):]
    signature = """static void oracle(const float *q, const uint16_t *key_data,
                   const uint16_t *value_data, int capacity, int live,
                   float *attended, float *scores) {
    const int pos = live - 1, layer = 0;
    const uint16_t (*keys)[4][capacity][64] = (const void *)key_data;
    const uint16_t (*values)[4][capacity][64] = (const void *)value_data;
    enum { HEADS = 12, KV_HEADS = 4, DIM = 64 };
"""
    return convert + softmax + signature + tail


def emit(name):
    if name == "oracle.inc":
        return oracle()
    if name == "v6_fp16_attention.h":
        return (HERE.parent / "tinybrain" / name).read_text()
    if name.startswith("sdk/"):
        sol = HERE.parent / "sol5_submit_v1"
        if (sol / "emit.py").read_text() != pinned(SOL, "sol5_submit_v1/emit.py"):
            raise ValueError("SOL5 support emitter differs from the pinned version")
        return subprocess.check_output([sys.executable, "-B", "emit.py", name], cwd=sol, text=True)
    source = (HERE / name).read_text()

    def include(match):
        line = source.count("\n", 0, match.end()) + 2
        return emit(match[1]) + f'\n#line {line} "{name}"'

    return f'#line 1 "{name}"\n' + re.sub(r'^#include "([^"]+)"', include, source, flags=re.M)


if __name__ == "__main__":
    sys.stdout.write(emit(sys.argv[1]))
