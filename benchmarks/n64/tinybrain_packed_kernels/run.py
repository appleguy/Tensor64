"""Build the synthetic host/ROM fixture in the ordinary Mac Pro build area."""
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
BUILD = "/Volumes/NVM/T64-build/tinybrain-packed-kernels-20261228"
SDK = "/Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain"
ROM = "tinybrain_packed_kernels.z64"
DONOR_REV = "d0008c617"
INCLUDE = re.compile(r'^#include "([^"]+)"$', re.MULTILINE)


def donor(path):
    return subprocess.check_output(
        ["git", "show", f"{DONOR_REV}:benchmarks/n64/{path}"], cwd=HERE, text=True
    )


def fixture():
    code = donor("v6_consumer_v1/consumer.c")
    start_host = code.index("#ifndef N64")
    model_end = code.index("int main(", start_host)
    # The native expected-value and host packed-lane code are shared as is.
    return code[:start_host] + code[start_host + len("#ifndef N64"):model_end]


def source(path):
    return INCLUDE.sub(
        lambda include: fixture() if include[1] == "v6c_fixture.inc"
        else source(path.parent / include[1]),
        path.read_text(),
    )


def mac(directory, *args, data=None):
    subprocess.run(
        ["fleet-ssh", "-C", directory, "mac.local", *args],
        input=data, text=True, check=True,
    )


def make(target, data=None):
    mac(
        BUILD, "bash", "-ec",
        'export TMPDIR="$PWD/obj"; export PATH="$2/bin:$PATH"; '
        'make -f <(printf "%s\\n" "$1") "N64_INST=$2" "$3"',
        "packed", (HERE / "Makefile").read_text(), SDK, target, data=data,
    )


def ares():
    script = donor("v6_k3_stripe/ares.sh")
    script = (
        script.replace("/Volumes/NVM/T64-build/v6-k3-stripe-20261228", BUILD)
        .replace("v6_k3_stripe", "tinybrain_packed_kernels")
        .replace("V6KV,END,mode=fallback,cases=12,errors=0,restored=1",
                 "TBPK,END,cases=11,bad=0")
        .replace("V6KV,END,", "TBPK,END,").replace("V6KV,FAIL,", "TBPK,FAIL,")
    )
    subprocess.run(["bash", "-ec", script], check=True)


def main(mode):
    if mode == "ares":
        ares()
        return
    mac("/Volumes/NVM/T64-build", "mkdir", "-p", BUILD + "/obj")
    if mode == "host":
        # Compile the two source units as one stdin translation unit on the host.
        # Rename the internal reducer to avoid colliding with the donor fixture.
        make("host", "#define TB_PK_HOST_TEST\n#define TB_PK_AUDIT\n"
             + "#define reduce reduce_kernel\n" + source(HERE / "packed_kernels.c")
             + "\n#undef reduce\n" + source(HERE / "check.c"))
    elif mode == "build":
        make("kernels", "#define TB_PK_AUDIT\n" + source(HERE / "packed_kernels.c"))
        make("check", "#define TB_PK_N64_CHECK\n" + source(HERE / "check.c"))
        make("embed", (HERE / "embed.S").read_text())
        make(ROM)
        make("audit")
    else:
        raise ValueError(mode)


if __name__ == "__main__":
    main(sys.argv[1])
