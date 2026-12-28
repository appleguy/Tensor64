"""Stream local sources and pinned transport through the existing placement build."""
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
PLACEMENT = HERE.parent
BASE = "8ddf1969cbce3595887a8d97eda12d6da764e450"


def pinned(name):
    return subprocess.check_output([
        "git", "cat-file", "blob",
        f"{BASE}:benchmarks/n64/sc64_joint_service/placement/{name}",
    ], cwd=HERE, text=True)


def emit(name):
    if name == "rules":
        return (pinned("Makefile").replace("sc64_pi_placement", "sc64_pi_crossing")
                .replace("T64 PI Location", "T64 PI Crossing")
                .replace("place27", "cross27").replace("pi_placement_host", "pi_crossing_host"))
    if name == "pattern.h" or name.startswith("sdk/"):
        if (PLACEMENT / "stream.py").read_text() != pinned("stream.py"):
            raise ValueError("placement support emitter differs from pin")
        return subprocess.check_output([
            sys.executable, "-B", "stream.py", name,
        ], cwd=PLACEMENT, text=True).replace("PLACE,IMAGE,", "CROSS,IMAGE,")
    source = (HERE / name).read_text()

    def include(match):
        line = source.count("\n", 0, match.end()) + 2
        return emit(match[1]) + f'\n#line {line} "{name}"'

    return f'#line 1 "{name}"\n' + re.sub(r'^#include "([^"]+)"', include, source, flags=re.M)


if __name__ == "__main__":
    sys.stdout.write(emit(sys.argv[1]))
