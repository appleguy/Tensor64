"""Compile synthetic same-entry controls with the original and transformed core."""
import argparse
from pathlib import Path
import re
import runpy
import subprocess
import sys

from transform import transform

HERE = Path(__file__).resolve().parent
N64 = HERE.parents[3]
CORE = "567acc7bbe8250c926701b03107e32457cde8452"
DUAL = "07b3c4105ea290260538e8d615423d712fda6593"
MODES = ("plain", "ahead", "dual")


def blob(ref, name):
    return subprocess.check_output(["git", "show", f"{ref}:benchmarks/n64/{name}"],
                                   cwd=N64, text=True)


def dual_source():
    path = N64/"tinybrain_answer_dual"
    for file in ("run.py", "projection.patch"):
        if (path/file).read_text() != blob(DUAL, f"tinybrain_answer_dual/{file}"):
            raise ValueError(f"dual donor drift: {file}")
    return runpy.run_path(str(path/"run.py"))["core_variant"]()


def source(mode, opt, witness=True):
    core = dual_source() if mode == "dual" else blob(CORE, "tinybrain/tinybrain.c")
    if opt:
        core = transform(core)

    def expand(text):
        return re.sub(r'^#include "([\w.]+)"$', lambda m: expand(
            blob(CORE, f"tinybrain/{m[1]}")), text, flags=re.M)

    header = "#define TB_V8\n"
    if mode != "plain":
        header += f"#define TB_PROJECT_{mode.upper()}\n"
    if witness:
        header += (f"#define TEST_OPT {int(opt)}\n"
                   "void test_whole(int,int,int);\n"
                   "#define TB_Q4_PAIR_OBSERVE test_whole\n")
    tail = (HERE/"test.c").read_text() if witness else ""
    return header+expand(core)+tail


def check(directory):
    for mode in MODES:
        results = []
        for opt in (False, True):
            binary = directory/f"{mode}-{'whole' if opt else 'control'}"
            subprocess.run(["clang", "-O2", "-std=c11", "-ffunction-sections",
                            "-fdata-sections", "-ffp-contract=off", "-fno-fast-math",
                            "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                            "-Wl,-dead_strip", "-x", "c", "-", "-lm", "-o", str(binary)],
                           input=source(mode,opt), text=True, check=True)
            results.append(subprocess.check_output([binary], text=True))
        if results[0]!=results[1] or not results[1].endswith("Q4NATIVE,END,ok=1\n"):
            raise ValueError(f"{mode} trace or numerics differed")
        print(f"MODE {mode}\n{results[1]}", end="", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path)
    p.add_argument("--stream", choices=MODES)
    p.add_argument("--control", action="store_true")
    args = p.parse_args()
    if args.stream:
        sys.stdout.write(source(args.stream, not args.control, witness=False))
    elif args.out:
        check(args.out.resolve())
    else:
        p.error("choose --out or --stream")


if __name__ == "__main__":
    main()
