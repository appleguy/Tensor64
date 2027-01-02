"""Check the linked fast-mode arm and the packed ROM's safe startup timing."""

import re
from pathlib import Path
import subprocess
import sys


def _is_arm_marker(row):
    parts = row.split()
    if len(parts) != 3:
        return False
    _addr, typ, name = parts
    return typ in ("T", "t") and (
        name == "t64_pwd0_arm_verified" or re.fullmatch(r"t64_pwd0_arm_verified_[0-9]+", name) is not None)


def main():
    tool, nm, elf, profile, *args = sys.argv[1:]
    if profile == "armed":
        symbols = subprocess.check_output([nm, "--defined-only", elf], text=True)
        if not any(_is_arm_marker(row) for row in symbols.splitlines()):
            raise SystemExit(f"{elf}: PWD0 requires the shared SC64 fast-mode arm readback")
    if args.count("--output") != 1:
        raise SystemExit("Expected one ROM output path")
    rom = Path(args[args.index("--output") + 1])
    subprocess.run([tool, *args], check=True)
    with rom.open("rb") as stream:
        header = stream.read(4)
    if header != bytes.fromhex("80371240"):
        raise SystemExit(f"{rom}: expected safe SC64 boot timing 80371240, got {header.hex()}")


if __name__ == "__main__":
    main()
