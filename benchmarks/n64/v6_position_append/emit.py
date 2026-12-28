"""Stream the immutable TinyBrain rotary/conversion code and bench sources."""
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
TB = "47c2b0cf2fec640a37727143a5a9f2f576feb8d3"
ATTN = "6a4f7c0df8c43a56c2c2657d38d408934551187a"
DONOR = HERE.parent / "v6_attention_v1"


def blob(ref, path):
    return subprocess.check_output(
        ["git", "cat-file", "blob", f"{ref}:benchmarks/n64/{path}"], cwd=HERE, text=True)


def numerics():
    src = blob(TB, "tinybrain/tinybrain.c")
    half = src[src.index("static float from_bits("):src.index("/* Bind the selected file.")]
    rotate = src[src.index("static void rotate("):src.index("static void softmax(")]
    begin = src.index("    for (int j = 0; j < DIM / 2; ++j) {", src.index("static void append_attention("))
    phase = src[begin:src.index("    if (query) rotate", begin)]
    frequency = next(line for line in src.splitlines() if "frequency[i] = powf(" in line)
    return (half + rotate + "static __attribute__((noinline)) void build_phase(int pos) {\n"
            + phase + "}\nstatic void init_frequency(void) {\n"
            + "    for (int i = 0; i < DIM / 2; ++i)\n" + frequency + "\n}\n")


def emit(name):
    if name == "numerics.inc":
        return numerics()
    if name == "rules":
        return (blob(ATTN, "v6_attention_v1/Makefile")
                .replace("v6_attention_v1", "v6_position_append")
                .replace("T64 V6 FP16 Attention", "T64 V6 Position Append")
                .replace("attention_host", "position_host")
                .replace("$(N64_CFLAGS) $(STRICT)", "$(N64_CFLAGS) $(STRICT) -mfix4300"))
    if name.startswith("sdk/"):
        if (DONOR / "emit.py").read_text() != blob(ATTN, "v6_attention_v1/emit.py"):
            raise ValueError("SDK donor emitter differs from the accepted pin")
        return subprocess.check_output([sys.executable, "-B", "emit.py", name], cwd=DONOR, text=True)
    source = (HERE / name).read_text()
    return f'#line 1 "{name}"\n' + re.sub(
        r'^#include "([^"]+)"',
        lambda m: emit(m[1]) + f'\n#line {source.count(chr(10), 0, m.end())+2} "{name}"',
        source, flags=re.M)


if __name__ == "__main__":
    print(emit(sys.argv[1]))
