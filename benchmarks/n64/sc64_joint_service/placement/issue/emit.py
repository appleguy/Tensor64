"""Stream this guest through the pinned cross27 build without copying inputs."""
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
CROSS = HERE.parent / "crossing"
BASE = "1c510356b581c15e9ce79201d26780b0c6a3cd3e"


def pinned(name):
    return subprocess.check_output([
        "git", "cat-file", "blob",
        f"{BASE}:benchmarks/n64/sc64_joint_service/placement/crossing/{name}",
    ], cwd=HERE, text=True)


def cross(name):
    if (CROSS / "emit.py").read_text() != pinned("emit.py"):
        raise ValueError("cross27 emitter differs from pin")
    return subprocess.check_output([sys.executable, "-B", "emit.py", name],
                                   cwd=CROSS, text=True)


def emit(name):
    if name == "driver":
        return pinned("build.sh").replace("sc64_pi_crossing.z64", "sc64_pi_issue.z64")
    if name == "rules":
        return (cross("rules").replace("T64 PI Crossing", "T64 PI Issue")
                .replace("cross27", "issue27").replace("pi_crossing", "pi_issue"))
    if name.startswith("sdk/"):
        return cross(name).replace("CROSS,IMAGE,", "ISSUE,IMAGE,")
    if name == "oracle.h":
        source = pinned("plan.h")
        return cross("pattern.h") + source[source.index("static uint32_t word_at"):
                                             source.index("static check buffer")]
    source = (HERE / name).read_text()

    def include(match):
        line = source.count("\n", 0, match.end()) + 2
        return emit(match[1]) + f'\n#line {line} "{name}"'

    return f'#line 1 "{name}"\n' + re.sub(r'^#include "([^"]+)"', include, source, flags=re.M)


if __name__ == "__main__":
    sys.stdout.write(emit(sys.argv[1]))
