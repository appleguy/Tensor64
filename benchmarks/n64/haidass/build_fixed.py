#!/usr/bin/env python3
"""Studio side of the PC check: assert the vectorised tile packer equals
v6_consumer_pack.encode_tile on 200 random tiles, then build on flux by piping
the inlined sources to gcc there (no source file of the kernels is stored on
flux). Needs numpy."""
import pathlib
import re
import subprocess
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
K = HERE.parent / "tinybrain_packed_kernels"
sys.path.insert(0, str(HERE.parents[2]))
sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True
from codesign.event_sim.v6_consumer_pack import encode_tile  # noqa: E402
from export_fixed import tiles  # noqa: E402

BUILD = "/mnt/d/t64/haidass-n64-20261230/build"
CFLAGS = "-O3 -march=native -ffp-contract=off -std=gnu11 -Wall"
INCLUDE = re.compile(r'^#include "([^"]+)"$', re.MULTILINE)


def source(path):
    def one(match):
        for folder in (path.parent, HERE, K):
            if (folder / match[1]).is_file():
                return source(folder / match[1])
        raise FileNotFoundError(match[1])
    return INCLUDE.sub(one, path.read_text())


def flux(command, data):
    subprocess.run(["ssh", "flux", command], input=data.encode(), check=True)


def main():
    q = np.random.default_rng(1).integers(0, 256, (200, 8, 144), np.uint8)
    got = tiles(q)
    for i in range(200):
        assert got[i].tobytes() == bytes(encode_tile("q4", [q[i, r].tobytes() for r in range(8)])), i
    print("packer equals encode_tile on 200 random tiles")
    flux(f"mkdir -p {BUILD} && /mnt/d/t64/lmeval-20261226/venv/bin/python -c 'import sys,marshal; marshal.dump("
         f'compile(sys.stdin.read(),"q4_fold","exec"), open("{BUILD}/q4fold.marshal","wb"))\'',
         (K / "q4_fold.py").read_text())
    pc = "#define HD_PC\n#define HD_TRACE\n"
    units = {
        "kernel": "#define TB_PK_HOST_TEST\n#define reduce reduce_kernel\n" + source(K / "q4_fold.c")
                  + "\n#undef reduce\n" + (HERE / "host_tile.c").read_text(),
        "model": pc + "#define TB_PK_HOST_TEST\n" + source(HERE / "haidass_fixed.c"),
        "main": pc + source(HERE / "check_fixed_main.c"),
    }
    for name, text in units.items():
        flux(f"gcc {CFLAGS} -x c -c -o {BUILD}/{name}.o -", text)
    flux(f"gcc -o {BUILD}/check_fixed {BUILD}/kernel.o {BUILD}/model.o {BUILD}/main.o -lm", "")
    print("built", BUILD + "/check_fixed")


if __name__ == "__main__":
    main()
