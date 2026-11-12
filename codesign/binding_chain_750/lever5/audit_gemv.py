#!/usr/bin/env python3
"""Reproduce T-23/G3 opcode identity, vector-op accounting, and production Ares check.

Host only: no SC64, ROM execution, or model server. Distinguish VU compute
instructions from scalar-issued vector loads, which do not occupy a VU slot.
"""
import argparse
from collections import Counter
import ctypes
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from codesign.rsp_superopt.search import paired_gemv as paired
from codesign.rsp_superopt.verify.engines import Ares, References
from codesign.rsp_superopt.verify.machine import decode
from codesign.rsp_superopt.verify.target import incumbent
from codesign.rsp_superopt.verify.tiles import Tile, pack_codes, tiles

KERNEL = ROOT / "benchmarks/n64/kernels/rsp_scaled_i4.S"
SCHEDULE = ROOT / "benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_sched.S"
PAIRED = ROOT / "benchmarks/n64/g3_champ16k_runtime_v1/rsp_scaled_i4_paired.S"
WINNER = ROOT / "codesign/rsp_superopt/search/winners/w1.inc"
ARES = "/Volumes/NVM/Tensor64-Private/rsp-equiv/T-22/engine/ares_equiv.dylib"
REFERENCE = "/Volumes/NVM/Tensor64-Private/rsp-equiv/T-22/engine/references.dylib"
PROFILE = "/Volumes/NVM/Tensor64-Private/rsp-superopt/T-23/profile-engine/profile.dylib"
# The paired overlay replaces only the loop's ABI registers: standalone s7
# counter -> production v0, s2 output-base -> t9, s3 output-base -> a2.
PRODUCTION_ABI_WORDS = {
    2: 0x34020002, 220: 0x2442ffff, 221: 0xcb242000,
    227: 0xcb252001, 231: 0x27390040, 233: 0xcb28207e,
    237: 0xcb29207f, 251: 0xe8c62000, 252: 0xe8c72001,
    253: 0x24c60040, 254: 0xe8ca207e, 255: 0x1440ff07,
    256: 0xe8cb207f,
}


def words(s):
    return [int(x, 16) for x in re.findall(r"(?m)^\s*\.word\s+(0x[\da-fA-F]{8})\b", s)]


def lines(s):
    return [line.strip() for line in s.splitlines() if line.strip()]


def check_source():
    baseline = KERNEL.read_text()
    selected = SCHEDULE.read_text()
    anchor, tail = ".Lbatch_inner_block:", " move t0, s3"
    base_body = baseline.split(anchor, 1)[1].split(tail, 1)[0]
    mode_body = selected.split(anchor, 1)[1].split(tail, 1)[0]
    assert mode_body.count("#if 1") == 1 and mode_body.count("#else") == 1
    assert mode_body.count("#endif") == 1
    enabled = mode_body.split("#if 1", 1)[1].split("#else", 1)[0]
    disabled = mode_body.split("#else", 1)[1].split("#endif", 1)[0]
    assert lines(disabled) == lines(base_body), "schedule fallback has changed"
    expected = words(WINNER.read_text())
    assert len(expected) == 218 and words(enabled) == expected, "not T-23 w1 words"
    baseline_words = incumbent("batch").words
    assert len(baseline_words) == 218 and len(expected) == len(baseline_words)
    return baseline_words, expected


def production_paired_program():
    body = PAIRED.read_text().split("ScaledGemv_Batch:", 1)[1]
    actual = words(body)
    prototype = paired.w[paired.body_start:-1]  # BREAK belongs only to harness
    assert len(actual) == len(prototype) == 257
    mismatches = {i for i, (a, b) in enumerate(zip(actual, prototype)) if a != b}
    assert mismatches == set(PRODUCTION_ABI_WORDS), mismatches
    for i, expected in PRODUCTION_ABI_WORDS.items():
        assert actual[i] == expected, (i, hex(actual[i]), hex(expected))
    # Synthetic input ABI; production's other command logic initializes these
    # pointers before the actual loop. Supply them without altering body words.
    abi = [paired.base.alu("ori", 25, 0, 0x800),
           paired.base.alu("ori", 6, 0, 0xC00)]
    return paired.w[:paired.body_start] + abi + actual + [13], paired.body_start + len(abi)


def op(word):
    # LPV is a native RSP vector memory load supported by the pinned Ares
    # bridge but intentionally outside the older T-22 subset decoder.
    if word >> 26 == 50 and (word >> 11) & 31 == 6:
        return "lpv"
    return decode(word).op


def counts_legacy(assembly):
    c = Counter(op(w) for w in assembly)
    c = Counter({k: v * 4 for k, v in c.items()})  # 4 x 512 MACs
    vu = sum(v for k, v in c.items() if k.startswith("v"))
    unpack = 4 * (c["vand"] // 4 + (c["vmudl"] // 4 - 1))
    dot = 4 * (4 + 60)  # four VMUDH + sixty VMADH in each 512-MAC loop
    assert (vu, unpack, dot) == (736, 384, 256)
    return dict(ops=dict(sorted(c.items())), vu=vu, unpack=unpack, dot=dot,
                epilogue=vu-unpack-dot,
                vector_memory=c["lqv"]+c["sqv"], scalar_vector_transfer=c["mtc2"])


def counts_paired(program, body_start):
    branches = [(i, i+1+decode(w).imm) for i, w in enumerate(program)
                if op(w) == "bne"]
    outer = paired.outer + 2
    inner = paired.inner + 2
    end_inner = next(i for i, dest in branches if dest == inner)
    end_outer = next(i for i, dest in branches if dest == outer)
    assert len(branches) == 2 and end_inner < end_outer
    c, dot, unpack = Counter(), 0, 0
    for i, w in enumerate(program):
        if i < body_start or op(w) == "break":
            continue
        factor = (1 if i < outer else 2 if i < inner else
                  8 if i <= end_inner+1 else 2 if i <= end_outer+1 else 1)
        name = op(w)
        c[name] += factor
        if (inner <= i <= end_inner+1 and name == "vmadn") or (
                end_inner+2 <= i <= end_outer+1 and name == "vmacf"):
            dot += factor
        if name == "vand":
            unpack += factor
    vu = sum(v for k, v in c.items() if k.startswith("v"))
    assert (unpack, dot) == (128, 256)
    return dict(ops=dict(sorted(c.items())), vu=vu, unpack=unpack, dot=dot,
                epilogue=vu-unpack-dot,
                vector_memory=c["lpv"]+c["lqv"]+c["sqv"],
                scalar_vector_transfer=c["mtc2"])


def profile(program, body_start, library):
    lib = ctypes.CDLL(library)
    f = lib.search_profile
    f.argtypes = [ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint8),
                  ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint64),
                  ctypes.c_uint]
    f.restype = ctypes.c_int
    counters = (ctypes.c_uint64 * 7168)()
    steps = f((ctypes.c_uint32 * 1024)(*program),
              (ctypes.c_uint8 * 4096)(), (ctypes.c_uint8 * 4096)(),
              counters, 4096)
    if steps < 0:
        raise RuntimeError("Ares profile did not reach BREAK")
    idx = range(body_start, len(program)-1)
    return dict(body_cycles=sum(counters[3*i] for i in idx)//3,
                body_dual_slots=sum(counters[3*i+2] for i in idx),
                body_stalls=sum(counters[3*i+1] for i in idx),
                executed_instructions=steps)


def run_exact(program, count, engine, ref):
    emulator, references = Ares(engine), References(ref)
    original = paired.w
    try:
        paired.w = program
        n = 0
        for tile in tiles(count=count):
            paired.run(tile, emulator, references)
            n += 1
        for code in (-8, 7):
            for act in (-32768, -8191, 8191, 32767):
                t = Tile(f"prod-edge-{code}-{act}", pack_codes(lambda r, c: code),
                         [act]*64, [32767]*4, [0]*32, bytes(4096))
                paired.run(t, emulator, references)
                n += 1
    finally:
        paired.w = original
    return n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiles", type=int, default=0,
                        help="seeded random tiles; 59 adversarial + 8 edge always")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--ares", default=os.getenv("ARES_EQUIV_LIBRARY", ARES))
    parser.add_argument("--reference", default=os.getenv("RSP_REFERENCE_LIBRARY", REFERENCE))
    args = parser.parse_args()
    if args.tiles < 0:
        parser.error("--tiles must be nonnegative")
    baseline, w1 = check_source()
    production, body_start = production_paired_program()
    l, p = counts_legacy(baseline), counts_paired(production, body_start)
    rows = {"schema": "t64-gemv-vu-accounting-v1", "tile_macs": 2048,
            "source_gate": "T-23 w1 exact 218 words; fallback matches baseline",
            "paired_gate": "257 production words match pinned prototype under 13 ABI edits",
            "legacy": l, "w1": {"ares_cycles": 803, "vu": l["vu"]},
            "paired": p, "not_physical": True}
    for v in (l, p):
        v["vu_per_mac"] = v["vu"]/2048
        v["unpack_per_mac"] = v["unpack"]/2048
        v["dot_per_mac"] = v["dot"]/2048
        v["epilogue_per_mac"] = v["epilogue"]/2048
        v["vector_memory_per_mac"] = v["vector_memory"]/2048
    if args.profile:
        rows["production_paired_profile"] = profile(production, body_start, PROFILE)
    rows["production_ares_exact_tiles"] = run_exact(production, args.tiles, args.ares, args.reference)
    body = json.dumps(rows, indent=2, sort_keys=True)+"\n"
    if args.out:
        args.out.write_text(body)
    print(body)


if __name__ == "__main__":
    main()
