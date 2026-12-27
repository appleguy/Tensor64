#!/usr/bin/env python3
"""Build the projection benchmark on the registered Mac SDK host."""
import argparse
from pathlib import Path
import shlex
import subprocess

from stream import BASE, PROJECTION, expand, git_source

FLAGS = """
PREINTERLEAVED REDUCE REDUCE_PADDED REDUCE_BREAK PI_PIPE PI_PIPE_DENSE
PI_PIPE_CHECKPOINT PI_PIPE_PERIOD PI_PIPE_TILE PI_PIPE_TILE_LEAN PI_PIPE_FULL_HEAD
PI_PIPE_RESIDENT
""".split()
SUPPORT = """
rsp_wfmt_q8_block.o rsp_wfmt_q8_pre.o rsp_q8_resident.o sc64aux.o
crash_recovery.o t64_status_romfs_text.o
""".split()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", default="/Volumes/NVM/T64-build/rsp-q8-pi-projection-20261227")
    parser.add_argument("--carrier", default="/Volumes/NVM/T64-build/rsp-q8-pi-full-resident-20261227/obj")
    parser.add_argument("--sdk", default="/Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain")
    parser.add_argument("--gap", default="0xa0")
    parser.add_argument("--tag", default="q8proj27")
    args = parser.parse_args()
    build, carrier, sdk = map(Path, (args.build, args.carrier, args.sdk))
    binary = carrier / "q8_pi_pipe_full_head.bin"

    def remote(cmd, source=None, cwd=build):
        line = shlex.join(map(str, ["env", f"N64_INST={sdk}", *cmd]))
        print(line, flush=True)
        subprocess.run(["fleet-ssh", "-C", str(cwd), "mac.local", line],
                       input=source, text=True, check=True)

    remote(["mkdir", "-p", build], cwd=build.parent)
    remote(["python3", "-", "q8_band_generated.h"], git_source(PROJECTION, f"{BASE}/export_q8_band.py"))
    c_source = expand(PROJECTION, f"{BASE}/q8_block_test.c")
    defines = [f"-DQ8_{flag}" for flag in FLAGS]
    math = ["-O2", "-g", "-fno-fast-math", "-ffp-contract=off"]
    remote(["cc", *math, *defines, "-fsanitize=address,undefined", "-I.",
            f'-DPROJECTION_CARRIER_BIN="{binary}"', "-x", "c", "-", "-o", "projection_host", "-lm"], c_source)
    remote(["bash", "-c", "./projection_host > host.log"])
    sdk_bin = sdk / "bin"
    target_lib = sdk / "mips64-elf/lib"
    remote([sdk_bin / "mips64-elf-gcc", *math, *defines, "-DQ8_PI_PIPE_TUNED", "-DQ8_PI_PIPE_TILE_CLEAR",
            f'-DT64_BUILD_SHA="{args.tag}"', "-march=vr4300", "-mtune=vr4300", "-mabi=o64",
            "-falign-functions=32", "-ffunction-sections", "-fdata-sections", "-std=gnu17",
            "-ftrapping-math", "-fno-associative-math", "-ftrivial-auto-var-init=pattern",
            "-DN64", "-I.", f"-I{sdk / 'mips64-elf/include'}", "-x", "c", "-", "-c", "-o", "projection.o"], c_source)
    ldflags = [
        f"--defsym=q8_pi_reduce_gap={args.gap}", "--wrap=debug_assert_func_f",
        f"-L{target_lib}", "-ldragon", "-lm", "-ldragonsys", f"-T{carrier / 'q8_pi_fixed_slots.ld'}",
        "--gc-sections", "--wrap=__do_global_ctors", "-Map=projection.elf.map"
    ]
    link = shlex.join(map(str, [
        "-o", "projection.elf", "projection.o", *(carrier / obj for obj in SUPPORT),
        "-lc", "-mabi=o64", *(f"-Wl,{flag}" for flag in ldflags)
    ]))
    remote(["bash", "-c", f"{shlex.quote(str(sdk_bin / 'mips64-elf-g++'))} -Wl,-T,<(cat) {link}"],
           git_source(PROJECTION, f"{BASE}/q8_pi_tile_clear.ld"))
    remote([sdk_bin / "n64sym", "projection.elf", "projection.elf.sym"])
    remote([sdk_bin / "mips64-elf-objcopy", "--strip-all", "projection.elf", "projection.elf.stripped"])
    remote([sdk_bin / "n64elfcompress", "-o", ".", "-c", "0", "projection.elf.stripped"])
    remote([sdk_bin / "n64tool", "--title", "T64 Q8 Projection", "--toc", "--output", "q8_pi_projection.z64",
            "--align", "256", "projection.elf.stripped", "--align", "8", "projection.elf.sym",
            "--offset", "520192", binary])


if __name__ == "__main__":
    main()
