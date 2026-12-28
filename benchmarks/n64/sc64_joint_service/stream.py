"""Resolve only the common support and the pinned Image C transport in memory."""
from functools import lru_cache
from pathlib import Path
import posixpath
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
BASE = "b0bfe570b6ec468a30a1aa97aa1a33159269a9ef"
TRANSPORT = "rsp_weight_format_bench/"


@lru_cache(None)
def source(name):
    if name.startswith("joint/"):
        return (HERE / name[6:]).read_text()
    return subprocess.check_output(
        ["git", "cat-file", "blob", f"{BASE}:benchmarks/n64/{name}"],
        cwd=HERE, text=True,
    )


def selected(text, first, stop):
    start = text.index(first)
    return text[start:text.index(stop, start)]


def sd_helpers():
    """Keep FAT resolution, stock firmware, recovery and recorder code together.

    Emit the original mix_case format for the existing marker + trace decoder.
    List geometry, the two-window checks and all timing live in this directory.
    """
    mixed = source(TRANSPORT + "q8_pi_sd_mixed.inc")
    front = selected(mixed, "#include <fatfs/ff.h>", "/* As in the extent fixture")
    front = front.replace("static unsigned mixed_poison[2];", "static unsigned mixed_poison;")
    init = selected(mixed, "static bool mixed_stop", "static bool mixed_prefill")
    init = init.replace("!mixed_find_poison(0) || !mixed_find_poison(1)",
                        "!(mixed_poison = poison_stripe(mixed_oracle))")
    mark = selected(mixed, "static bool mixed_mark", "static bool mixed_wait")
    tail = selected(mixed, "static bool mixed_snapshot", "#endif")
    tail = tail.replace("next > 0x1c00", "next >= 0x1c00")
    return front + init + mark + "static bool mixed_wait(mix_case *m);\n" + tail


def expand(name):
    if name == "joint/sd_transport.h":
        return sd_helpers()
    text = source(name)
    if name == TRANSPORT + "q8_pi_pipe_mode6.inc":
        text = text.replace("Q8PIPE,IMAGE,", "JOINT,IMAGE,")

    def header(match):
        path = posixpath.normpath(posixpath.join(posixpath.dirname(name), match[1]))
        line = text.count("\n", 0, match.end()) + 2
        return expand(path) + f'\n#line {line} "{name}"'

    return f'#line 1 "{name}"\n' + re.sub(r'^#include "([^"]+)"', header, text, flags=re.M)


if __name__ == "__main__":
    sys.stdout.write(expand(sys.argv[1]))
