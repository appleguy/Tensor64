"""Build the current TinyBrain N64 sources on mac.local without staging them.

The default links the mixed v6 planner bundle. Name tinybrain_v8.z64
or tinybrain.z64 explicitly for the stock controls. Use n1-host for the
N1 placement and executable host replay. No console operations.
"""
import argparse
from pathlib import Path
import re
import shlex
import subprocess
import sys

from active_experts import source


OUT = Path("/Volumes/NVM/T64-build/tinybrain-v8-query-20261227")
SDK = "/Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain"

# Use the no-copy ELF stripping recipe from ../v6_attention_v1. Leave the
# SDK's %.z64 target-specific variables and %.elf linker recipe in charge.
PACKAGE = """
tinybrain_v8.z64 tinybrain.z64: %.z64: $(BUILD_DIR)/%.elf
	$(N64_SYM) $< $<.sym
	$(N64_OBJCOPY) --strip-all $< $<.stripped
	$(N64_ELFCOMPRESS) -o $(dir $<) -c $(N64_ROM_ELFCOMPRESS) $<.stripped
	$(N64_TOOL) $(N64_TOOLFLAGS) --toc --output $@ --align 256 $<.stripped --align 8 $<.sym
	$(N64_GCCPREFIX_TRIPLET)nm -n -S $< > $(basename $<).nm
	zhash $@
"""


def remote(*args, directory=OUT, data=None, capture=False):
    return subprocess.run(["fleet-ssh", "-C", str(directory), "mac.local", *args],
                          input=data, text=True, check=True,
                          stdout=subprocess.PIPE if capture else None).stdout


def build_plan(target):
    if not target:
        raise ValueError("the stock SDK builder needs an explicit ROM target")
    rules = Path(__file__).with_name("Makefile").read_text()
    # Quoted headers are already expanded by source(). Declare the absent
    # prerequisites to make, so every object retains its real source name.
    inputs = set(re.findall(r"\$\((?:CORE|SOURCE)_DIR\)/([\w.]+\.[ch])", rules))
    rules += "\n.PHONY: " + " ".join(sorted(inputs)) + "\n" + PACKAGE
    env = ["env", f"N64_INST={SDK}", f"TMPDIR={OUT}/build"]
    make = [*env, "bash", "-ec",
            'gmake -f <(printf "%s\\n" "$1") SOURCE_DIR=. CORE_DIR=. "${@:2}"',
            "stream", rules]
    make.append(target)

    # Ask make for the complete commands, including the flags inherited from
    # the ROM target. Only change the input transport and emit stack reports.
    plan = remote(*make, "-Bn", capture=True)
    objects = []
    for line in plan.splitlines():
        if " -c " not in line or " -o " not in line:
            continue
        command = shlex.split(line)
        if not command[0].endswith("mips64-elf-gcc"):
            continue
        index = command.index("-c") + 1
        unit = Path(command[index]).name
        if unit not in inputs or not unit.endswith(".c"):
            raise ValueError(f"unexpected build input {unit}")
        obj = command[command.index("-o") + 1]
        command[index:index + 1] = ["-pipe", "-fstack-usage", "-x", "c", "-"]
        objects.append((unit, obj, [*env, *command]))
    if not objects:
        raise ValueError(f"no cross compiler commands in make plan\n{plan}")
    return make, objects


def main():
    entry = Path(__file__).resolve().parents[1] / "tinybrain_staged_native/planner_build.py"
    if sys.argv[1:2] == ["n1-host"]:
        return subprocess.call([sys.executable, "-B", str(entry), *sys.argv[1:]])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", nargs="?", default="planned",
                        choices=("planned", "tinybrain_v8.z64", "tinybrain.z64"))
    parser.add_argument("--bundle", type=Path, help="planner bundle (defaults to T64_PLAN)")
    parser.add_argument("--output", type=Path, help="fresh SDK directory for the planned build")
    parser.add_argument("--check", action="store_true", help="check the selected planner inputs offline")
    args = parser.parse_args()
    target = args.target
    if target == "planned":
        command = [sys.executable, "-B", str(entry)]
        if args.bundle:
            command.extend(["--bundle", str(args.bundle)])
        if args.output:
            command.extend(["--output", str(args.output)])
        if args.check:
            command.append("--check")
        return subprocess.call(command)
    if args.bundle or args.output or args.check:
        parser.error("planner options require the planned target")
    remote("mkdir", "-p", str(OUT / "build"), directory=OUT.parent)
    make, objects = build_plan(target)
    for unit, obj, command in objects:
        print(f"{unit} -> {obj}", flush=True)
        remote(*command, data=source(unit, None))
        make.extend(["-o", obj])
    # -o protects the newly streamed objects but also hides their new mtimes
    # from make. Force a fresh link and packaging even on subsequent builds.
    remote(*make, "-B")


if __name__ == "__main__":
    raise SystemExit(main())

# Author · sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.23
