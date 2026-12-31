#!/usr/bin/env python3
"""Build a haidass console ROM on mac.local with the packed-kernel recipe of
tinybrain_packed_kernels (read only). One C file, plus optional generated
headers that it includes by name.

    console_build.py NAME GUEST.c [HEADER_DIR [LBA [DEFINE...]]]

HEADER_DIR may be "". LBA is the first card sector of the weight file; without
it the ROM is for the emulator.
"""
import pathlib
import subprocess
import sys

sys.dont_write_bytecode = True
HERE = pathlib.Path(__file__).resolve().parent
K = HERE.parent / "tinybrain_packed_kernels"
sys.path.insert(0, str(K))
import run_q4_fold as fold  # noqa: E402
sys.path.insert(0, str(HERE))
import gen_top  # noqa: E402

base, runner, strip = fold.base, fold.runner, fold.strip
ROOT = "/Volumes/NVM/T64-build/haidass-n64-20261231"
INCLUDE = base.INCLUDE


def source(path, folders):
    def one(match):
        if match[1] == "top_model.h":
            return gen_top.PRELUDE + gen_top.c_model(gen_top.variant())
        if match[1].endswith(("sc64aux.h", "crash_recovery.h", "t64_status.h")):
            return source(path.parent / match[1], folders)
        for folder in (path.parent, *folders):
            if (folder / match[1]).is_file():
                return source(folder / match[1], folders)
        if match[1] == "hd_layout.h":
            return match[0]  # read only under HD_LAYOUT; the compiler says if it is missing
        raise FileNotFoundError(match[1])
    return INCLUDE.sub(one, path.read_text())


def main(name, guest, headers=None, lba=None, *defines):
    base.BUILD = f"{ROOT}/{name}"
    base.SDK = "/Users/tech/.local/share/n64-toolchain"
    base.mac("/Volumes/NVM/T64-build", "mkdir", "-p", base.BUILD + "/obj")
    folders = [HERE, K] + ([pathlib.Path(headers)] if headers else [])
    runner.make_extra("q4_fold", fold.microcode())
    runner.make_extra("q4_strip", strip.microcode())
    attention = fold.runner.attention.RULES
    runner.RULES += attention.replace("attention", "top4")
    runner.make_extra("top4", gen_top.variant())
    runner.RULES += attention.replace("attention", "att8")
    runner.make_extra("att8", (HERE / "attention8.S").read_text())
    base.make("kernels", (f"#define HD_LBA {int(lba)}u\n" if lba else "")
              + "".join(f"#define {d}\n" for d in defines)
              + source(pathlib.Path(guest).resolve(), folders))
    base.make("check", "typedef int haidass_unused;\n")
    base.make("embed", (K / "embed.S").read_text()
              + '\n#define TB_PK_Q4S_BIN "obj/q4_strip.bin"\n' + (K / "q4_strip_embed.S").read_text()
              + '\n#define TB_PK_Q4F_BIN "obj/q4_fold.bin"\n' + (K / "q4_fold_embed.S").read_text()
              + '\n.section .rodata\n.balign 16\n.globl top4_code, top4_end\n'
              + 'top4_code:\n.incbin "obj/top4.bin"\ntop4_end:\n'
              + '.balign 16\n.globl att8_code, att8_end\natt8_code:\n.incbin "obj/att8.bin"\natt8_end:\n')
    for target, sdk in (("sc64aux", "sc64aux.c"), ("crash_recovery", "crash_recovery.c"),
                        ("status", "common/t64_status.c")):
        base.make(target, subprocess.check_output(
            [sys.executable, "-B", "emit.py", "sdk/" + sdk], cwd=K.parent / "sol5_submit_v1", text=True))
    base.make(base.ROM)
    base.mac(base.BUILD, "zhash", base.ROM)


if __name__ == "__main__":
    main(*sys.argv[1:])
