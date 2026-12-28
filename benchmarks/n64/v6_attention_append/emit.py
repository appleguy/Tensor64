"""Stream accepted TinyBrain numerics and SDK support into the isolated build."""
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ATTN = "6a4f7c0df8c43a56c2c2657d38d408934551187a"
TB = "4e7a9e08d85ace709b7a57ffdfe506cb3453a83b"
DONOR = HERE.parent / "v6_attention_v1"


def blob(rev, name):
    return subprocess.check_output(
        ["git","cat-file","blob",f"{rev}:benchmarks/n64/{name}"],cwd=HERE,text=True)


def donor(target):
    if (DONOR / "emit.py").read_text() != blob(ATTN,"v6_attention_v1/emit.py"):
        raise ValueError("changed grouped-attention donor emitter")
    return subprocess.check_output([sys.executable,"-B","emit.py",target],cwd=DONOR,text=True)


def emit(name):
    if name in ("oracle.inc","v6_fp16_attention.h") or name.startswith("sdk/"):
        return donor(name)
    if name == "append_conversion.inc":
        source = blob(TB,"tinybrain/tinybrain.c")
        start = source.index("static uint32_t bits_of(")
        stop = source.index("static float from_half(",start)
        half = source.index("/* Round to nearest, ties to even.")
        end = source.index("/* Bind the pinned publisher file.",half)
        return source[start:stop]+source[half:end]
    source = (HERE / name).read_text()
    return f'#line 1 "{name}"\n'+re.sub(
        r'^#include "([^"]+)"',
        lambda m: emit(m[1])+f'\n#line {source.count(chr(10),0,m.end())+2} "{name}"',
        source, flags=re.M)


def rules():
    return blob(ATTN,"v6_attention_v1/Makefile").replace(
        "v6_attention_v1","v6_attention_append").replace(
        "T64 V6 FP16 Attention","T64 V6 KV Append").replace(
        "$(N64_CFLAGS) $(STRICT)","$(N64_CFLAGS) $(STRICT) -mfix4300")


if __name__ == "__main__":
    name = sys.argv[1]
    print(rules() if name == "rules" else emit(name))
