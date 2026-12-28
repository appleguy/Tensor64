"""Stream the bounded host test and ROM translation units into the Mac build."""
from pathlib import Path
import re
import subprocess
import sys

HERE = Path(__file__).resolve().parent
N64 = HERE.parent
SHARED = "ad566a565cc10d0fec47a926f68a676d14959262"
PIN = "/Volumes/NVM/T64-build/tinybrain-inventory-20261228"
ROM = "tinybrain_inventory.z64"
SDK = "/Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain"
UNITS = {
    "main": HERE / "main.c",
    "inventory": HERE / "inventory.c",
    "status": N64 / "common/t64_status.c",
    "sc64aux": N64 / "sc64aux.c",
    "crash_recovery": N64 / "crash_recovery.c",
}


def git(*args):
    return subprocess.check_output(["git", *args], cwd=HERE, text=True)


def source(path):
    if path.parent == HERE:
        body = path.read_text()
    else:
        body = git("show", f"{SHARED}:benchmarks/n64/{path.relative_to(N64)}")

    def expand(match):
        name = match[1]
        include = path.parent / name
        if not include.is_file():
            include = N64 / name
        return source(include) + f'\n#line {body[:match.end()].count(chr(10))+2} "{path.name}"'

    return f'\n#line 1 "{path.name}"\n' + re.sub(r'^#include "([^"]+)"$', expand, body, flags=re.M)


def mac(*args, content=None):
    subprocess.run(["fleet-ssh", "-C", PIN, "mac.local", *args],
                   input=content, text=True, check=True)


def make(target, *args, content=None):
    mac("bash", "-ec",
        'export TMPDIR="$PWD/obj"; export PATH="$2/bin:$PATH"; '
        'make -f <(printf "%s\n" "$1") "N64_INST=$2" "${@:3}"',
        "inventory", (HERE / "Makefile").read_text(), SDK, target, *args,
        content=content)


def run():
    subprocess.run(["fleet-ssh", "-C", "/Volumes/NVM/T64-build", "mac.local",
                    "mkdir", "-p", f"{PIN}/obj"], check=True)
    if sys.argv[1] == "host":
        make("host", content=source(UNITS["inventory"]) + source(HERE / "test_inventory.c"))
        return

    mac(f"test ! -e {ROM} || test -w {ROM}")
    paths = [str(p.name) for p in HERE.iterdir() if p.suffix in {".c", ".h", ".py"} or p.name == "Makefile"]
    rev = git("log", "-1", "--format=%H", "--", ".").strip()
    if git("status", "--porcelain", "--", *paths):
        raise SystemExit("Commit the inventory sources before sealing a ROM.")
    print(f"inventory_source={rev} shared_source={SHARED} sdk={SDK}", flush=True)
    mac(f"{SDK}/bin/mips64-elf-gcc", "--version")
    for name, path in UNITS.items():
        make("stream", f"BUILD_SHA={rev[:8]}", f"OBJECT=obj/{name}.o", content=source(path))
    make(ROM)


if __name__ == "__main__":
    run()
