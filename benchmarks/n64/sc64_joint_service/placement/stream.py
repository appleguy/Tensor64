"""Emit the pinned joint issue loop with two isolated additions for the placement probe."""
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
BASE = "fcd2a25d2b7501557378e71f675da6f94fb2c11e"


def base(name):
    return subprocess.check_output(
        ["git", "cat-file", "blob", f"{BASE}:benchmarks/n64/sc64_joint_service/{name}"],
        cwd=HERE, text=True,
    )


def support(name):
    # The immutable joint build already pins all common and Image C support.
    wrapper = HERE.parent / "stream.py"
    if wrapper.read_text() != base("stream.py"):
        raise ValueError("joint support wrapper differs from pin")
    text = subprocess.check_output(
        [sys.executable, "-B", str(wrapper), name], cwd=HERE, text=True)
    return text.replace("JOINT,IMAGE,", "PLACE,IMAGE,")


def issue():
    text = base("train.h")
    for old, new in (
        ("final, join_hi;", "final, join_hi, vi, vi_hi;"),
        ("uint32_t destination, unsigned chunk)", "uint32_t destination, unsigned chunk, unsigned mask)"),
        ("destination + off;", "destination + (off ^ mask);"),
        ("s->join_hi = count_read();",
         "s->join_hi = count_read();\n        s->vi = current_line();\n        s->vi_hi = count_read();"),
    ):
        if text.count(old) != 1:
            raise ValueError(f"unexpected train fragment {old}")
        text = text.replace(old, new)
    return text


def expand(name):
    if name == "issue.h":
        return issue()
    if name == "pattern.h":
        text = base("plan.h")
        return text[text.index("static inline uint32_t pattern"):text.index("static void pi_prefill")]
    if name.startswith("sdk/"):
        return support(name[4:])
    text = (HERE / name).read_text()

    def header(match):
        line = text.count("\n", 0, match.end()) + 2
        return expand(match[1]) + f'\n#line {line} "{name}"'

    return f'#line 1 "{name}"\n' + re.sub(r'^#include "([^"]+)"', header, text, flags=re.M)


if __name__ == "__main__":
    sys.stdout.write(expand(sys.argv[1]))
