"""Pipe the wide-only source and immutable libdragon support to the toolchain."""
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
BASE = "8ddf1969cbce3595887a8d97eda12d6da764e450"
TARGET = "benchmarks/n64/sc64_joint_service/placement/"


def pinned(name):
    text = subprocess.check_output(
        ["git", "cat-file", "blob", f"{BASE}:{TARGET}{name}"], cwd=ROOT, text=True)
    if (ROOT.parent / name).read_text() != text:
        raise ValueError(f"placement dependency changed: {name}")
    return text


def emit(name):
    if name == "rules":
        rules = pinned("Makefile").replace("sc64_pi_placement", "sc64_pi_wide")
        return rules.replace("T64 PI Location", "T64 Wide PI").replace("place27", "wide27").replace(
            "pi_placement_host", "pi_wide_host").replace("--wrap=debug_assert_func_f",
            "--wrap=debug_assert_func_f --wrap=register_VI_handler --wrap=unregister_VI_handler")
    if name == "pattern.h" or name.startswith("sdk/"):
        pinned("stream.py")
        return subprocess.check_output([sys.executable, "-B", "stream.py", name],
            cwd=ROOT.parent, text=True).replace("PLACE,IMAGE,", "WIDE,IMAGE,")
    text = (ROOT / name).read_text()

    def include(match):
        line = text.count("\n", 0, match.end()) + 2
        return emit(match[1]) + f'\n#line {line} "{name}"'

    return f'#line 1 "{name}"\n' + re.sub(r'^#include "([^"]+)"', include, text, flags=re.M)


if __name__ == "__main__":
    print(emit(sys.argv[1]))
