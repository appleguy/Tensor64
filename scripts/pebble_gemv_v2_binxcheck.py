#!/usr/bin/env python3
"""Cross-check the ASSEMBLED v2 kernel with the independent T-22 word decoder.

Assembles benchmarks/n64/rsp/pebble_tile_gemv_v2.S per width with the libdragon
rsp.inc flow (mips64-elf-gcc), then executes the binary words in
codesign/rsp_superopt/verify/machine.py (extended here, in memory only, with
LPV and SLLV) and compares every output row with the fixed-point reference.
This catches encoding mistakes (element fields, offset scaling) that the
text-level interpreter in pebble_gemv_v2.py cannot see.  HOST evidence.

Usage: pebble_gemv_v2_binxcheck.py --tiles pack.tiles.t64 --toolchain DIR [--chunks N]
"""
from __future__ import annotations

import argparse
import json
import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
import pebble_gemv_v2 as v2  # noqa: E402
from codesign.rsp_superopt.verify import machine as M  # noqa: E402

SRC = (ROOT / "codesign/rsp_superopt/verify/machine.py").read_text()


def extended_machine():
    """machine.execute plus LPV (lwc2 sub 6, offset*8) and SLLV, in memory."""
    ns = dict(vars(M))
    code = SRC.split("def execute(", 1)[1]
    code = "def execute(" + code
    code = code.replace(
        "        elif op in {'lqv','sqv','ldv'}:",
        "        elif op == 'lpv':\n"
        "            a = (g[rs]+imm) & 4095\n"
        "            assert e == 0 and a % 8 == 0\n"
        "            v[rt] = [d[(a+j)&4095] << 8 for j in range(8)]\n"
        "        elif op == 'sllv':\n"
        "            g[rd] = (g[rt] << (g[rs] & 31)) & 0xffffffff\n"
        "        elif op in {'lqv','sqv','ldv'}:")
    exec(compile(code, "machine_ext", "exec"), ns)
    base_decode = M.decode

    def decode(w):
        if w >> 26 == 0 and w & 63 == 4:
            return M.Decoded("sllv", w >> 21 & 31, w >> 16 & 31, w >> 11 & 31)
        if w >> 26 == 50 and (w >> 11 & 31) == 6:
            return M.Decoded("lpv", w >> 21 & 31, w >> 16 & 31, e=w >> 7 & 15,
                             imm=M.sx(w, 7) * 8)
        if w >> 26 == 18 and (w >> 21 & 31) >= 16 and (w & 63) in (5, 14, 6, 13):
            name = {5: "vmudm", 14: "vmadn", 6: "vmudn", 13: "vmadm"}[w & 63]
            return M.Decoded(name, rd=w >> 6 & 31, rs=w >> 11 & 31, rt=w >> 16 & 31,
                             e=w >> 21 & 15)
        return base_decode(w)
    ns["decode"] = decode
    return ns["execute"]


def assemble(text: str, toolchain: Path) -> list[int]:
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "k.S"
        src.write_text("#include <rsp.inc>\n.text\n" + text)
        obj, binf = Path(td) / "k.o", Path(td) / "k.bin"
        subprocess.run([str(toolchain / "bin/mips64-elf-gcc"), "-c", "-x", "assembler-with-cpp",
                        "-march=mips1", "-mabi=32", f"-I{toolchain}/mips64-elf/include",
                        "-o", str(obj), str(src)], check=True)
        subprocess.run([str(toolchain / "bin/mips64-elf-objcopy"), "-O", "binary",
                        "-j", ".text", str(obj), str(binf)], check=True)
        raw = binf.read_bytes()
    return list(struct.unpack(f">{len(raw) // 4}I", raw))


def width_text(full: str, bits: int, a0: int, t9: int, a1: int, a3: int) -> str:
    lines = full.splitlines()
    s = lines.index(f".Lentry{bits}v2:")
    e = next(i for i in range(s, len(lines)) if lines[i].strip() == "break")
    setup = [f"    ori a0, $0, {a0}", f"    ori t9, $0, {t9}", f"    ori a1, $0, {a1}",
             f"    ori a3, $0, {a3}"]
    return "    .set noreorder\n" + "\n".join(setup + lines[s:e + 1]) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles", type=Path, required=True)
    ap.add_argument("--toolchain", type=Path, required=True)
    ap.add_argument("--kernel", type=Path, default=v2.KERNEL)
    ap.add_argument("--chunks", type=int, default=40)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    execute = extended_machine()
    full = args.kernel.read_text()
    rng = random.Random(args.seed)
    by = {4: [], 5: [], 6: []}
    for name, bits, rows, pad, blob in v2.read_tiles(args.tiles):
        for g in range(pad // 64):
            for r8 in range((rows + 7) // 8):
                by[bits].append((rows, g, r8, blob))
    res = {"evidence": "HOST: assembled words executed by machine.py (+LPV/SLLV)",
           "by_width": {}}
    COEF, OUT, DATA = 0x000, 0x100, 0x200
    for bits in (4, 5, 6):
        B = v2.NBYTES[bits]
        BB = 8 * B + 16
        mism = rows_checked = 0
        steps = 0
        words_cache = {}
        for c in range(args.chunks):
            nblk = 1 + c % 6
            pick = rng.sample(by[bits], nblk)
            blocks = [v2.til02_block(t[3], bits, t[0], t[1], t[2]) for t in pick]
            xs = [rng.randint(-16, 16) for _ in range(64)] if c % 3 else [rng.choice((-16, 16)) for _ in range(64)]
            d = bytearray(4096)
            d[COEF:COEF + 224] = v2.coef_table(bits, xs)
            for i, (u, sc) in enumerate(blocks):
                d[DATA + i * BB:DATA + (i + 1) * BB] = v2.pack_block(bits, u, sc)
            key = nblk
            if key not in words_cache:
                words_cache[key] = assemble(width_text(full, bits, DATA, DATA + (nblk - 1) * BB,
                                                       COEF, OUT + 32), args.toolchain)
            st = execute(words_cache[key], bytes(d), max_steps=400 * 8 * nblk + 2000)
            steps += st.steps
            for i, (t, (u, sc)) in enumerate(zip(pick, blocks)):
                base = OUT + 32 + 32 * i
                lo = struct.unpack(">8H", st.dmem[base:base + 16])
                hi = struct.unpack(">8h", st.dmem[base + 16:base + 32])
                got = [(hi[r] << 16) | lo[r] for r in range(8)]
                nrows = min(8, t[0] - 8 * t[2])
                exp = [v2.sx(e_, 32) for e_ in v2.ref_block(bits, u, sc, xs)]
                mism += sum(1 for a_, b_ in zip(got[:nrows], exp[:nrows]) if a_ != b_)
                rows_checked += nrows
        res["by_width"][f"{bits}b"] = {"rows": rows_checked, "mismatches": mism,
                                       "machine_steps": steps,
                                       "image_words": len(words_cache[1])}
    res["ok"] = all(w["mismatches"] == 0 for w in res["by_width"].values())
    txt = json.dumps(res, indent=2)
    if args.json:
        args.json.write_text(txt + "\n")
    print(txt)
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
