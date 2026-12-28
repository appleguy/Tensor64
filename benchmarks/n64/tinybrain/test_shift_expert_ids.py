"""Off-console checks for TB_SHIFT_EXPERT_IDS. Stream source to a C compiler.
Run from a clean build directory with an existing c128 support-object directory.
No ROM is built. The Mac Pro helper can prefix the commands with fleet-ssh.
"""
from pathlib import Path
import argparse
import re
import subprocess

ROOT = Path(__file__).resolve().parent

# Match the stock .z64 compile/link flags without invoking its packaging rule.
RULES = r"""
N64_INST ?= $(HOME)/.local/share/n64-toolchain
BUILD_DIR := obj
include $(N64_INST)/include/n64.mk
N64_CFLAGS += -O3 -fno-fast-math -ffp-contract=off
core:
	$(N64_CC) $(CFLAGS) $(N64_CFLAGS) -DTB_N64 -DTB_CONTEXT=128 $(FLAGS) -x c -c - -o obj/$(NAME).o
obj/$(NAME).elf: CXX = $(N64_CXX)
obj/$(NAME).elf: LDFLAGS += $(N64_LDFLAGS)
obj/$(NAME).elf: $(SUPPORT)/$(ENTRY).o $(SUPPORT)/sd_reader.o obj/$(NAME).o $(SUPPORT)/vocab.o
dump: obj/$(NAME).elf
	$(N64_OBJDUMP) -d $< > obj/$(NAME).lst
	$(N64_GCCPREFIX_TRIPLET)nm -n -S $< > obj/$(NAME).nm
"""

def source(name):
    src = (ROOT / name).read_text()
    def replace(m):
        line = src.count("\n",0,m.end())+2
        return source(m[1]) + f'\n#line {line} "{name}"'
    return f'#line 1 "{name}"\n'+re.sub(r'^#include "([^"]+)"',replace,src,flags=re.M)


def run(prefix, cmd, *args, data=None):
    subprocess.run([*prefix,"bash","-ec",'export TMPDIR="$PWD/obj"\n'+cmd,"check",*args],
                   input=data, text=True, check=True)


def build(prefix, support):
    run(prefix, "mkdir -p obj")
    for head in (False,True):
        for shift in (False, True):
            name = ("headcache" if head else "tinybrain") + ("_shift" if shift else "")
            flags = (["-DTB_HEAD_CACHE"] if head else []) + (["-DTB_SHIFT_EXPERT_IDS=1"] if shift else [])
            run(prefix, r'''
make -B -f <(printf "%s\n" "$1") NAME="$2" FLAGS="$3" ENTRY="$4" SUPPORT="$5" core
make -f <(printf "%s\n" "$1") NAME="$2" FLAGS="$3" ENTRY="$4" SUPPORT="$5" dump </dev/null
''', RULES, name, " ".join(flags), "main_cache" if head else "main", support,
                data=source("tinybrain.c"))


def host(prefix):
    run(prefix,"mkdir -p obj")
    # The expanded header exposes its optional inline helpers to -Wunused-function.
    flags = ["-std=c11","-O3","-ffp-contract=off","-fno-fast-math",
             "-Wall","-Wextra","-Werror","-Wno-unused-function"]
    run(prefix,'cc "$@" -x c -c - -o obj/host_vocab.o',*flags,data=source("vocab.c"))
    for head in (False,True):
        for shift in (False,True):
            variant = (["-DTB_HEAD_CACHE"] if head else []) + (["-DTB_SHIFT_EXPERT_IDS=1"] if shift else [])
            tag = ("cache" if head else "direct") + ("_shift" if shift else "_base")
            for test in ("test_shift_expert_ids","test_core","test_head_cache"):
                if test == "test_head_cache" and not head:
                    continue
                opts = [s for s in variant if test != "test_head_cache" or s != "-DTB_HEAD_CACHE"]
                if test == "test_shift_expert_ids":
                    opts.extend(["-fsanitize=address,undefined","-fno-sanitize-recover=all"])
                elif test == "test_head_cache":
                    opts.append("-Wno-sign-compare")  # legacy unsigned read counter
                run(prefix, r'''
out="obj/$1"
shift
cc "$@" -x c - -x none obj/host_vocab.o -o "$out"
"$out" > "$out.log"
cat "$out.log"
''',f"{test}_{tag}",*flags,*opts,data=source(test+".c"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("link","host","check"))
    parser.add_argument("--support",default="../tinybrain-128-20261227/vocab/build")
    parser.add_argument("--runner",nargs=argparse.REMAINDER,default=[])
    options = parser.parse_args()
    if options.action == "link":
        build(options.runner,options.support)
    elif options.action == "host":
        host(options.runner)
    else:
        run(options.runner,'python3 -B - "$1"',options.support,
            data=(ROOT/"test_shift_link.py").read_text())
