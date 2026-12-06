#!/usr/bin/env python3
"""Bit-exact host check of the rsplib Mamba scan v4 block (no console, no Ares).

Assembles ../kernels/mamba_scan_v4.inc for the RSP, runs one 128-state row per
machine.py execution with preloaded DMEM, and compares the updated planar state
and the int64 dot with the mode-3 model in gen_scan_fixture_v4.py.

Layout (DMEM):
  0x420  state row, lo plane 256 B then hi plane 256 B
  0x620  Bq[128]     0x720  Cq[128]     0x820  rc (dA15, pad, K)
  0x840  dot (big-endian int64)
  0x900  broadcast constants {1, 0x4000, 0x3FFF, 0xC000}

machine.py has no jr, so the block's terminal `jr ra; nop` becomes `break`.
The RSPQ driver is exercised by Ares, not here.
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
KERNEL = HERE.parent / "kernels/mamba_scan_v4.inc"
BODY_MARK = "# ---- body"

ST_STATE = 0x420
ST_BQ = 0x620
ST_CQ = 0x720
ST_RC = 0x820
ST_DOT = 0x840
ST_CONST = 0x900

CONSTS = (0x0001, 0x4000, 0x3FFF, 0xC000)


def toolchain() -> Path:
    import os
    for p in (os.environ.get("N64_INST"), "/Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain",
              str(Path.home() / ".local/share/n64-toolchain")):
        if p and (Path(p) / "bin/mips64-elf-gcc").is_file():
            return Path(p)
    raise SystemExit("N64_INST not found (need mips64-elf-gcc)")


def build_row_code(work: Path) -> list[int]:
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
           "    li a0, 0x%X" % ST_STATE, "    li a1, 0x%X" % ST_BQ,
           "    li a2, 0x%X" % ST_CQ, "    li a3, 0x%X" % ST_RC,
           "    li v0, 0x%X" % ST_DOT, "    li t5, 0x%X" % ST_CONST,
           *body, "    break", "    nop"]
    (work / "row.S").write_text("\n".join(src) + "\n")
    tc = toolchain()
    obj, bin_ = work / "row.o", work / "row.bin"
    subprocess.run([str(tc / "bin/mips64-elf-gcc"), "-c", "-march=mips1", "-mabi=32",
                    f"-I{tc}/mips64-elf/include", "-o", str(obj), str(work / "row.S")],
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


def row_dmem(st, dA15, K, Bq, Cq) -> bytes:
    d = bytearray(4096)
    lo = struct.pack(">%dH" % len(st), *[v & 0xFFFF for v in st])
    hi = struct.pack(">%dH" % len(st), *[(v >> 16) & 0xFFFF for v in st])
    d[ST_STATE:ST_STATE + 256] = lo
    d[ST_STATE + 256:ST_STATE + 512] = hi
    d[ST_BQ:ST_BQ + 256] = struct.pack(">%dh" % len(Bq), *Bq)
    d[ST_CQ:ST_CQ + 256] = struct.pack(">%dh" % len(Cq), *Cq)
    d[ST_RC:ST_RC + 8] = struct.pack(">Hxxi", dA15, K)
    for i, c in enumerate(CONSTS):
        d[ST_CONST + 16 * i:ST_CONST + 16 * (i + 1)] = struct.pack(">8H", *([c] * 8))
    return bytes(d)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", type=Path,
                    default=REPO / "codesign/rsp_superopt/verify/machine.py")
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--work", type=Path, default=None)
    args = ap.parse_args()

    sys.path.insert(0, str(HERE))
    import gen_scan_fixture_v4 as gen

    work = args.work or Path(tempfile.mkdtemp(prefix="scan-v4-check-"))
    work.mkdir(parents=True, exist_ok=True)
    words = build_row_code(work)
    if len(words) > 1024:
        raise SystemExit(f"kernel is {len(words)} words, machine.py limit is 1024")
    machine = load_machine(args.machine)

    fixtures = [("layer", gen.layer_fixture()),
                ("heavy", gen.heavy_fixture()),
                ("edge", gen.edge_fixture())]
    total_bad = 0
    for name, rows in fixtures:
        n = len(rows) if not args.max_rows else min(len(rows), args.max_rows)
        state_bad = dot_bad = clamp_rows = 0
        for i in range(n):
            st, dA15, K, Bq, Cq = rows[i]
            st2, dot = gen.row_model(st, dA15, K, Bq, Cq)
            if any(abs(v) == gen.SAT for v in st2):
                clamp_rows += 1
            got = machine.execute(words, row_dmem(st, dA15, K, Bq, Cq),
                                  max_steps=8192)
            gs = bytes(got.dmem[ST_STATE:ST_STATE + 512])
            gd = bytes(got.dmem[ST_DOT:ST_DOT + 8])
            state_bad += sum(a != b for a, b in zip(gs, gen.row_bytes(st2)))
            dot_bad += sum(a != b for a, b in zip(gd, struct.pack(">q", dot)))
        print(f"CHECK,fixture={name},rows={n},clamp_rows={clamp_rows},"
              f"state_mismatches={state_bad},dot_mismatches={dot_bad},words={len(words)}")
        total_bad += state_bad + dot_bad
    print(f"CHECK,DONE,ok={1 if total_bad == 0 else 0}")
    return 0 if total_bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
