"""Expand the opt-in synthetic guest in memory, using fixed stock transport."""
from pathlib import Path
import re
import struct
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
WIDE = ROOT.parent / "wide"
BASE = "c4e528db90fe2bbf3f6ea9c3075890ab8292f7aa"
NAME = "sc64_pi_combine"


def pinned(name):
    data = subprocess.check_output(
        ["git", "cat-file", "blob",
         f"{BASE}:benchmarks/n64/sc64_joint_service/placement/wide/{name}"],
        cwd=ROOT, text=True)
    if (WIDE / name).read_text() != data:
        raise ValueError(f"wide dependency changed: {name}")
    return data


def wide(name):
    pinned("emit.py")
    return subprocess.check_output([sys.executable, "-B", "emit.py", name],
                                   cwd=WIDE, text=True)


def f32(x):
    return struct.unpack(">f", struct.pack(">f", x))[0]


def bits(x):
    return struct.unpack(">I", struct.pack(">f", x))[0]


def sample(plane, i):
    # Generate the same normal floats independently of C bitfield construction.
    u = (0x71624d09 + (plane * 768 + i) * 0x9e3779b1) & 0xffffffff
    u ^= u >> 16
    u = (u * 0x7feb352d) & 0xffffffff
    u ^= u >> 15
    m = 1 + (u % (1 << 23)) * 2**-23
    return (-m if u >> 31 else m) * 2**(((u >> 23) & 3) - 3)


def oracle():
    # All inputs are exactly representable. Products fit binary64, and the
    # dyadic summands here stay close enough to round each add via binary64.
    prob = [f32(x / 1000) for x in (371, 289, 203, 137)]
    expected = []
    reversed_diff = 0
    for i in range(768):
        p = [f32(sample(r + 1, i) * prob[r]) for r in range(4)]

        def finish(order):
            acc = 0.0
            for value in order:
                acc = f32(value + acc)
            return bits(f32(sample(0, i) + acc))

        expected.append(finish(p))
        reversed_diff += expected[-1] != finish(p[::-1])
    assert reversed_diff > 0
    return ("static const uint32_t expected[768] = {\n" +
            "\n".join(",".join(f"0x{x:08x}u" for x in expected[j:j+8]) + ","
                      for j in range(0, 768, 8)) +
            "\n};\nenum { REVERSE_DIFF = %d };\n" % reversed_diff)


def emit(name):
    if name == "driver":
        return pinned("build.sh").replace("sc64_pi_wide.z64", NAME + ".z64")
    if name == "rules":
        result = (wide("rules").replace("sc64_pi_wide", NAME)
                  .replace("T64 Wide PI", "T64 PI Combine")
                  .replace("wide27", "comb27").replace("pi_wide_host", "pi_combine_host"))
        return result.replace("-x c", "-fno-fast-math -ffp-contract=off -x c")
    if name == "oracle.h":
        return oracle()
    if name == "display.h":
        return pinned(name)
    if name == "pattern.h" or name.startswith("sdk/"):
        return wide(name).replace("WIDE,IMAGE,", "COMB,IMAGE,")
    source = (ROOT / name).read_text()

    def include(match):
        line = source.count("\n", 0, match.end()) + 2
        return emit(match[1]) + f'\n#line {line} "{name}"'

    return f'#line 1 "{name}"\n' + re.sub(r'^#include "([^"]+)"', include, source, flags=re.M)


if __name__ == "__main__":
    print(emit(sys.argv[1]))
