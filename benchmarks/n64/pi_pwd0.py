"""Check the linked fast-mode arm and the packed ROM's safe startup timing."""

from pathlib import Path
import subprocess
import sys


def main():
    tool, nm, elf, profile, *args = sys.argv[1:]
    if profile == "armed":
        symbols = subprocess.check_output([nm, "--defined-only", elf], text=True)
        if not any(row.split()[1:] == ["T", "t64_pwd0_arm_verified"]
                   for row in symbols.splitlines()):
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
