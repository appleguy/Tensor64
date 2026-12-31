#!/usr/bin/env python3
"""Make bands.h on flux (needs build_fixed.py first). Usage: console_bands.py OUT.h"""
import subprocess
import sys

sys.dont_write_bytecode = True
from build_fixed import BUILD, CFLAGS, HERE, K, flux, source  # noqa: E402

BIG = BUILD.rsplit("/", 1)[0]
unit = ("#define TB_PK_HOST_TEST\n#define reduce reduce_kernel\n" + source(K / "q4_fold.c")
        + "\n#undef reduce\n" + (HERE / "host_tile.c").read_text() + source(HERE / "console_bands.c"))
flux(f"gcc {CFLAGS} -x c -c -o {BUILD}/bands.o - && gcc -o {BUILD}/bands {BUILD}/bands.o {BUILD}/model.o -lm", unit)
with open(sys.argv[1], "wb") as out:
    subprocess.run(["ssh", "flux", f"token=$(head -n1 {BIG}/prompts.txt | cut -d' ' -f1); {BUILD}/bands "
                    f"{BIG}/haidass-fixed.bin {BIG}/haidass-fixed-n64.bin $token"], stdout=out, check=True)
