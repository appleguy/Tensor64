"""Compose the pinned signed dual benchmark and the isolated checkpoint arms."""
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
DONOR = HERE.parent / "v6_signed_pi"
PIN = "8d8e8ed7bf0f2035a8962accdb93e2c2bdf4f537"
TILE = HERE.parents[3] / (
    "codesign/l1-20261211/cycle-12b-20261212/specialists/"
    "v6-weight-c128-20261227/layout/tile/rsp_q6_tile.S"
)


def donor(target):
    for name in ("emit.py", "guest.inc", "plan.h", "host.inc"):
        pinned = subprocess.check_output(
            ["git", "cat-file", "blob", f"{PIN}:benchmarks/n64/v6_signed_pi/{name}"],
            cwd=HERE, text=True,
        )
        if (DONOR / name).read_text() != pinned:
            raise ValueError(f"changed .38 donor: {name}")
    return subprocess.check_output(
        [sys.executable, "-B", "emit.py", target], cwd=DONOR, text=True
    )


def local(name):
    return (HERE / name).read_text()


def guest():
    src = donor("guest")
    prefix = src[:src.index("enum {\n    PI_PAGE =")]
    profile = src[src.index("static pipe_profile profile;"):src.index("static unsigned inspect_packet(")]
    receipt = src[src.index("static void emit_profile("):src.index("static bool one_case(")]
    return (prefix + local("plan.h") + profile + receipt + local("guest.inc") + "\n#endif\n").replace(
        "V6X,", "V6CP,"
    )


def host():
    src = donor("host")
    prefix = src[:src.index("enum {\n    PI_PAGE =")]
    return prefix + local("plan.h") + local("host.inc")


if __name__ == "__main__":
    name = sys.argv[1]
    if name == "guest":
        out = guest()
    elif name == "host":
        out = host()
    elif name == "rules":
        out = donor(name).replace("v6_signed_pi", "v6_split_checkpoint").replace(
            "T64 V6 Signed PI", "T64 V6 Split CP"
        )
    elif name == "q6":
        out = TILE.read_text()
    else:
        out = donor(name)
    print(out)
