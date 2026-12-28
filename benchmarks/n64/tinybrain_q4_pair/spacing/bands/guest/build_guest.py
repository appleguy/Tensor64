"""Build the synthetic guest with the existing Mac SDK and streamed sources."""
from pathlib import Path
import re
import shlex
import subprocess
import sys

HERE = Path(__file__).resolve().parent
N64 = HERE.parents[3]
sys.path.insert(0, str(N64 / "tinybrain_q4_pair"))
from build import SDK, remote

OUT = Path("/Volumes/NVM/T64-build/tinybrain-q4-bands-20261228")
REF = "e67a1307a3dd2cbfee856471a8c4acf5bedbedae"
PAIR_REF = "8b25161fed41eeb2f6759bad8cce028a2a8b9126"
ROM = "tinybrain_q4_bands"
UNITS = {"guest": HERE/"guest.c", "status": N64/"common/t64_status.c",
         "sc64aux": N64/"sc64aux.c", "recovery": N64/"crash_recovery.c"}
RULES = r"""
.DEFAULT_GOAL := tinybrain_q4_bands.z64
BUILD_DIR := build
include $(N64_INST)/include/n64.mk
N64_ROM_ELFCOMPRESS = 0
CPPFLAGS += -DQ4BG_N64 -DT64_STATUS_FONTS_ROMFS -DT64_STATUS_NO_SCREENSHOTS
N64_CFLAGS += -O3 -fno-fast-math -ffp-contract=off -mfix4300
OBJECTS = $(addprefix build/,guest.o status.o sc64aux.o recovery.o)
build/tinybrain_q4_bands.elf: LDFLAGS += --wrap=debug_assert_func_f
build/tinybrain_q4_bands.elf: $(OBJECTS)
.PHONY: guest.c status.c sc64aux.c recovery.c
build/%.o: %.c
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@
tinybrain_q4_bands.z64: %.z64: build/%.elf
	$(N64_SYM) $< $<.sym
	$(N64_OBJCOPY) --strip-all $< $<.stripped
	$(N64_ELFCOMPRESS) -o $(dir $<) -c $(N64_ROM_ELFCOMPRESS) $<.stripped
	$(N64_TOOL) --title "TinyBrain Q4 Bands" --toc --output $@ --align 256 $<.stripped --align 8 $<.sym
"""


def source(path):
    relative = path.relative_to(N64)
    if path.parent == HERE:
        src = path.read_text()
    else:
        ref = PAIR_REF if relative.parts[0] == "tinybrain_q4_pair" else REF
        src = subprocess.check_output(
            ["git", "show", f"{ref}:benchmarks/n64/{relative.as_posix()}"],
            cwd=N64, text=True)
    result = [f'#line 1 "{relative}"']
    for number, line in enumerate(src.splitlines(), 1):
        m = re.fullmatch(r'#include "([^"]+)"', line)
        if m:
            include = next((p for root in (path.parent, N64)
                            if (p := (root/m[1]).resolve()).is_file()), None)
            if include:
                result.extend((source(include), f'#line {number+1} "{relative}"'))
                continue
        result.append(line)
    return "\n".join(result)+"\n"


def main():
    def mac(*command, **kwargs):
        return remote(*command, directory=OUT, **kwargs)

    remote("mkdir", "-p", str(OUT/"build"), directory=OUT.parent)
    mac("test", "!", "-e", f"{ROM}.z64")
    env = ["env", f"N64_INST={SDK}", f"TMPDIR={OUT}/build"]
    make = [*env, "bash", "-ec", 'gmake -f <(printf "%s\\n" "$1") "${@:2}"',
            "stream", RULES]
    plan = mac(*make, "-Bn", capture=True)
    built = {}
    for line in plan.splitlines():
        if " -c " not in line or " -o " not in line:
            continue
        cmd = shlex.split(line)
        if not cmd[0].endswith("mips64-elf-gcc"):
            continue
        out = cmd[cmd.index("-o")+1]
        unit = Path(out).stem
        index = cmd.index("-c")+1
        cmd[index:index+1] = ["-pipe", "-fstack-usage", "-x", "c", "-"]
        print(shlex.join(cmd), flush=True)
        mac(*env, *cmd, data=source(UNITS[unit]))
        built[unit] = out
    if set(built) != UNITS.keys():
        raise RuntimeError("incomplete compiler plan")
    for out in built.values():
        make.extend(("-o", out))
    mac(*make, "-B")
    mac("zhash", f"{ROM}.z64", f"build/{ROM}.elf")
    mac("wc", "-c", f"{ROM}.z64")


if __name__ == "__main__":
    main()
