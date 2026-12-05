#!/usr/bin/env python3
"""Bit-exact host check of the rsplib Mamba scan block (no console, no Ares).

Assembles the block body from ../kernels/mamba_scan_v3.inc for the RSP, runs it
in codesign/rsp_superopt/verify/machine.py with preloaded DMEM (one 4-row tile
per run), and compares the updated state and dots with the integer model in
gen_scan_fixture.py.  machine.py has no jal/jr/DMA, so the block's terminal
`jr ra` becomes `break` and the driver is not exercised here (Ares does that).
"""
from __future__ import annotations

import argparse
import importlib.util
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
KERNEL = HERE.parent / "kernels/mamba_scan_v3.inc"
BODY_MARK = "# ---- body"

ST_STATE = 0x420
ST_BC = 0xC20
ST_RC = 0xE20
ST_PART = 0xE40
ST_DOTS = 0xEC0


def toolchain() -> Path:
    for p in (os.environ.get("N64_INST"), "/Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain",
              str(Path.home() / ".local/share/n64-toolchain")):
        if p and (Path(p) / "bin/mips64-elf-gcc").is_file():
            return Path(p)
    raise SystemExit("N64_INST not found (need mips64-elf-gcc)")


def build_tile_code(work: Path) -> list[int]:
    lines = KERNEL.read_text().splitlines()
    cut = next(i for i, ln in enumerate(lines) if ln.startswith(BODY_MARK))
    macros, body = lines[:cut], lines[cut + 1:]
    while body and not body[-1].strip():
        body.pop()
    if body[-2].split()[:1] != ["jr"] or "ra" not in body[-2]:
        raise SystemExit("kernel body must end with jr ra; nop")
    body = body[:-2]
    src = ['#include <rsp.inc>', *macros,
           "    .text", "    .set noreorder",
           "    li a0, 0x%X" % ST_STATE, "    li a1, 0x%X" % ST_RC,
           "    li a2, 0x%X" % ST_BC, "    li a3, 0x%X" % (ST_BC + 256),
           "    li v0, 0x%X" % ST_PART, "    li v1, 0x%X" % ST_DOTS,
           *body, "    break", "    nop"]
    (work / "tile.S").write_text("\n".join(src) + "\n")
    tc = toolchain()
    obj, bin_ = work / "tile.o", work / "tile.bin"
    subprocess.run([str(tc / "bin/mips64-elf-gcc"), "-c", "-march=mips1", "-mabi=32",
                    f"-I{tc}/mips64-elf/include", "-o", str(obj), str(work / "tile.S")],
                   check=True)
    subprocess.run([str(tc / "bin/mips64-elf-objcopy"), "-O", "binary",
                    "--only-section=.text", str(obj), str(bin_)], check=True)
    data = bin_.read_bytes()
    if len(data) % 4:
        raise SystemExit("text size is not a multiple of 4")
    return list(struct.unpack(">%dI" % (len(data) // 4), data))


def load_machine(path: Path):
    spec = importlib.util.spec_from_file_location("rsp_machine", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def fixture_dmem(rows, rc, B, C) -> bytes:
    d = bytearray(4096)
    for r, row in enumerate(rows):
        d[ST_STATE + 256 * r:ST_STATE + 256 * (r + 1)] = struct.pack(">%dh" % len(row), *row)
    d[ST_RC:ST_RC + 4 * len(rc)] = b"".join(struct.pack(">hh", r, c) for r, c in rc)
    d[ST_BC:ST_BC + 256] = struct.pack(">%dh" % len(B), *B)
    d[ST_BC + 256:ST_BC + 512] = struct.pack(">%dh" % len(C), *C)
    return bytes(d)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", type=Path,
                    default=REPO / "codesign/rsp_superopt/verify/machine.py")
    ap.add_argument("--max-tiles", type=int, default=0)
    ap.add_argument("--work", type=Path, default=None)
    args = ap.parse_args()

    sys.path.insert(0, str(HERE))
    import gen_scan_fixture as gen

    work = args.work or Path(tempfile.mkdtemp(prefix="scan-check-"))
    work.mkdir(parents=True, exist_ok=True)
    words = build_tile_code(work)
    machine = load_machine(args.machine)

    fixtures = [("layer", *gen.layer_fixture()), ("edge", *gen.edge_fixture())]
    total_bad = 0
    for name, state, rc, B, C in fixtures:
        tiles = len(state) // 4
        if args.max_tiles:
            tiles = min(tiles, args.max_tiles)
        state_bad = dot_bad = 0
        for tile in range(tiles):
            r0 = 4 * tile
            rows = state[r0:r0 + 4]
            rcs = rc[r0:r0 + 4]
            expect_state, expect_dots = [], []
            for i in range(4):
                st2, dot = gen.step_row(rows[i], rcs[i], B, C)
                expect_state.append(struct.pack(">%dh" % gen.D_STATE, *st2))
                expect_dots.append(struct.pack(">i", dot))
            got = machine.execute(words, fixture_dmem(rows, rcs, B, C), max_steps=8192)
            gs = bytes(got.dmem[ST_STATE:ST_STATE + 1024])
            gd = bytes(got.dmem[ST_DOTS:ST_DOTS + 16])
            state_bad += sum(a != b for a, b in zip(gs, b"".join(expect_state)))
            dot_bad += sum(a != b for a, b in zip(gd, b"".join(expect_dots)))
        print(f"CHECK,fixture={name},tiles={tiles},rows={4*tiles},"
              f"state_mismatches={state_bad},dot_mismatches={dot_bad},words={len(words)}")
        total_bad += state_bad + dot_bad
    print(f"CHECK,DONE,ok={1 if total_bad == 0 else 0}")
    return 0 if total_bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
