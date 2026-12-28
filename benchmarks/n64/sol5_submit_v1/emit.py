"""Stream pinned SOL5 and status inputs directly into the build."""
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = "benchmarks/n64/"
SOL5 = "b5acb9284e7e047c1226a6c88b8b85a99edba4d2"
CORE = "7ba89a8d196624e31a654b57bb09f4f2028e3c1c"
CROSS = "1c510356b581c15e9ce79201d26780b0c6a3cd3e"
CROSS_DIR = HERE.parent / "sc64_joint_service" / "placement" / "crossing"


def pinned(ref, path):
    return subprocess.check_output(["git", "cat-file", "blob", f"{ref}:{ROOT}{path}"],
                                   cwd=HERE, text=True)


def emit(name):
    if name == "overlay":
        return pinned(SOL5, "sol5_pipeline_v1/rsp_gemv_pipeline.S")
    if name == "unpack.inc":
        src = pinned(SOL5, "sol5_pipeline_v1/main.c")
        return src[src.index("static inline void unpack_dots"):src.index("static bool guards_ok")]
    if name == "fp16.inc":
        src = pinned(CORE, "e2e_decoder_v1/e2e_core.c")
        return src[src.index("static inline float e_fp16_to_fp32"):src.index("void e_engram_prefetch")]
    if name.startswith("sdk/"):
        if (CROSS_DIR / "emit.py").read_text() != pinned(
                CROSS, "sc64_joint_service/placement/crossing/emit.py"):
            raise ValueError("cross27 support emitter changed")
        return subprocess.check_output([sys.executable, "-B", "emit.py", name],
                                       cwd=CROSS_DIR, text=True)
    src = (HERE / name).read_text()

    def include(match):
        line = src.count("\n", 0, match.end()) + 2
        return emit(match[1]) + f'\n#line {line} "{name}"'

    return f'#line 1 "{name}"\n' + re.sub(r'^#include "([^"]+)"', include, src, flags=re.M)


if __name__ == "__main__":
    sys.stdout.write(emit(sys.argv[1]))
