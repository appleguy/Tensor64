"""Synthetic Q6 exactness and VR4300 object comparison, with no ROM."""
import argparse
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
CORE = "e67a1307a3dd2cbfee856471a8c4acf5bedbedae"
SDK = "/Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain/bin/mips64-elf"


def core_file(name):
    return subprocess.check_output(["git", "show", f"{CORE}:benchmarks/n64/tinybrain/{name}"],
                                   cwd=HERE, text=True)


def source():
    core = core_file("tinybrain.c")
    def section(begin, end):
        return core[core.index(begin):core.index(end)]
    return ("#include <stdint.h>\n#include <string.h>\n" +
            section("static float from_bits(", "static uint32_t bits_of(") +
            section("static float from_half(", "/* Round to nearest,") +
            section("static inline float scale_of(", '#ifdef TB_V8\n#include "v8_blocks.h"') +
            core_file("v8_blocks.h") + (HERE / "ordered.h").read_text() +
            (HERE / "bench.c").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "time", "object"))
    parser.add_argument("output")
    args = parser.parse_args()
    common = ["-O3", "-fno-fast-math", "-ffp-contract=off"]
    if args.mode == "object":
        output = args.output
        subprocess.run(["fleet-ssh", "-C", "/Volumes/NVM/T64-build", "mac.local", SDK + "-gcc",
                        *common, "-march=vr4300", "-mtune=vr4300", "-mabi=o64", "-mfix4300",
                        "-DQ6_OBJECT_ONLY", "-x", "c", "-c", "-", "-o", output],
                       input=source(), text=True, check=True)
        subprocess.run(["fleet-ssh", "-C", "/Volumes/NVM/T64-build", "mac.local",
                        SDK + "-objdump", "-dr", output], check=True)
    else:
        options = (["-fsanitize=address,undefined", "-fno-sanitize-recover=all"]
                   if args.mode == "check" else ["-DQ6_TIME"])
        subprocess.run(["clang", *common, *options, "-std=c11", "-x", "c", "-", "-o", args.output],
                       input=source(), text=True, check=True)
        subprocess.run([str(Path(args.output).resolve())], check=True)


if __name__ == "__main__":
    main()
