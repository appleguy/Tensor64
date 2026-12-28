"""Stream the synthetic Q4 pair probe to the existing Mac libdragon SDK."""
from pathlib import Path
import shlex
import subprocess

HERE = Path(__file__).resolve().parent
SDK = "/Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain"
OUT = Path("/Volumes/NVM/T64-build/tinybrain-q4-pair-20261228")
CORE = "e67a1307a3dd2cbfee856471a8c4acf5bedbedae"
RULES = r"""
.DEFAULT_GOAL := tinybrain_q4_pair.z64
BUILD_DIR := build
include $(N64_INST)/include/n64.mk
N64_ROM_TITLE = TinyBrain Q4 Pair
N64_ROM_ELFCOMPRESS = 0
N64_CFLAGS += -O3 -fno-fast-math -ffp-contract=off -mfix4300 -DTB_Q4_N64

.PHONY: test.c
build/test.o: test.c
	$(CC) $(CPPFLAGS) $(CFLAGS) -c test.c -o $@
build/tinybrain_q4_pair.elf: build/test.o
tinybrain_q4_pair.z64: %.z64: $(BUILD_DIR)/%.elf
	$(N64_SYM) $< $<.sym
	$(N64_OBJCOPY) --strip-all $< $<.stripped
	$(N64_ELFCOMPRESS) -o $(dir $<) -c $(N64_ROM_ELFCOMPRESS) $<.stripped
	$(N64_TOOL) --title "TinyBrain Q4 Pair" --toc --output $@ --align 256 $<.stripped --align 8 $<.sym
"""


def remote(*args, directory=OUT, data=None, capture=False):
    return subprocess.run(["fleet-ssh", "-C", str(directory), "mac.local", *args],
                          input=data, text=True, check=True,
                          stdout=subprocess.PIPE if capture else None).stdout


def main():
    remote("mkdir", "-p", str(OUT/"build"), directory=OUT.parent)
    header = "benchmarks/n64/tinybrain/v8_blocks.h"
    baseline = subprocess.check_output(["git", "show", f"{CORE}:{header}"],
                                       cwd=HERE, text=True)
    pair = (HERE/"q4_pair.h").read_text().replace('#include "../tinybrain/v8_blocks.h"', baseline)
    source = (HERE/"test.c").read_text().replace('#include "q4_pair.h"', pair)
    env = ["env", f"N64_INST={SDK}", f"TMPDIR={OUT}/build"]
    make = [*env, "bash", "-ec", 'gmake -f <(printf "%s\\n" "$1") "${@:2}"',
            "stream", RULES]
    plan = remote(*make, "-Bn", capture=True)
    line, = [s for s in plan.splitlines() if " -c test.c " in s]
    compile_cmd = shlex.split(line)
    index = compile_cmd.index("test.c")
    compile_cmd[index:index+1] = ["-pipe", "-fstack-usage", "-x", "c", "-"]
    print(shlex.join(compile_cmd), flush=True)
    remote(*env, *compile_cmd, data=source)
    remote(*make, "-o", "build/test.o", "-B")
    remote("zhash", "tinybrain_q4_pair.z64", "build/tinybrain_q4_pair.elf")
    remote("wc", "-c", "tinybrain_q4_pair.z64")


if __name__ == "__main__":
    main()
