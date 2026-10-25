#!/usr/bin/env python3
"""Per-pack weight check directory: builder generator and independent golden for the ROM check functions.

For each layer record of an x5v6 core file (map_stream_layer order: per matrix codes then scales, each 64 B aligned, then
attn_norm, ffn_norm, two step embeds) the directory holds 352 B:
  7 x 48 B  lane-sum signature of the matrix codes (what the wcheck RSP kernel DMAs out: v25, v26, v27, 8 big-endian
            halfwords each; 16 B code vector n goes to v25/v26/v27/v26 for n % 4 = 0/1/2/3, sums mod 2^16)
  8 B + 8 B Fletcher-64 s1, s2 (big-endian u64 words: s1 += w; s2 += s1, mod 2^64) over the seven scale ranges in matrix
            order followed by the CPU tail (norms and step embeds, from layer_cpu_off() to the record end)
The directory (T64WCK01) is appended to each core file at a 64 B aligned offset; header bytes 32..39 hold (offset u32,
count u32) and 40..47 the magic, bytes the existing parser never reads.
Design: docs/research_notes/2026-10-24_fast_pi_per_pack_check_integration_design_v1.md.
"""
from __future__ import annotations

import struct

import numpy as np

MAGIC = b"T64WCK01"
ENTRY_BYTES = 352
SIG_BYTES = 48
NMAT = 7
ALIGN = 64


def _align(n: int) -> int:
    return (n + ALIGN - 1) // ALIGN * ALIGN


def layer_regions(shapes: list[tuple[int, int]]) -> dict:
    """Offsets inside one layer record, mirroring map_stream_layer: [(code_off, code_len, scale_off, scale_len)] and cpu_off."""
    q = 0
    mats = []
    for rows, cols in shapes:
        code_off, code_len = q, rows * cols // 2
        q = _align(q + code_len)
        scale_off, scale_len = q, (rows // 8) * ((cols + 63) // 64) * 2
        q = _align(q + scale_len)
        mats.append((code_off, code_len, scale_off, scale_len))
    return {"mats": mats, "cpu_off": q}


def lane_signature_ref(codes: bytes) -> bytes:
    """Plain-loop reference of lane_signature (used by the tests)."""
    if len(codes) % 1024:
        raise ValueError("matrix codes are not whole 1,024 B tiles")
    acc = {25: [0] * 8, 26: [0] * 8, 27: [0] * 8}
    for n in range(len(codes) // 16):
        reg = (25, 26, 27, 26)[n % 4]
        vec = codes[16 * n:16 * n + 16]
        a = acc[reg]
        for lane in range(8):
            a[lane] = (a[lane] + ((vec[2 * lane] << 8) | vec[2 * lane + 1])) & 0xFFFF
    return b"".join(struct.pack(">8H", *acc[r]) for r in (25, 26, 27))


def lane_signature(codes: bytes) -> bytes:
    """48 B: v25, v26, v27 lane sums (8 x u16 big-endian each) of the 16 B vectors of `codes`."""
    if len(codes) % 1024:
        raise ValueError("matrix codes are not whole 1,024 B tiles")
    sums = np.frombuffer(codes, dtype=">u2").reshape(-1, 4, 8).astype(np.uint64).sum(axis=0)
    v = {25: sums[0], 26: sums[1] + sums[3], 27: sums[2]}
    return b"".join(struct.pack(">8H", *[int(x) & 0xFFFF for x in v[r]]) for r in (25, 26, 27))


def fletcher64(data: bytes) -> tuple[int, int]:
    if len(data) % 8:
        raise ValueError("fletcher input is not a whole number of 64-bit words")
    s1 = s2 = 0
    mask = (1 << 64) - 1
    for (w,) in struct.iter_unpack(">Q", data):
        s1 = (s1 + w) & mask
        s2 = (s2 + s1) & mask
    return s1, s2


def check_scale_tail(record: bytes, regions: dict) -> bytes:
    """The bytes the CPU Fletcher covers: seven scale ranges in matrix order, then record[cpu_off:]."""
    parts = [record[so:so + sl] for (_, _, so, sl) in regions["mats"]]
    parts.append(record[regions["cpu_off"]:])
    return b"".join(parts)


def layer_entry(record: bytes, shapes: list[tuple[int, int]]) -> bytes:
    regions = layer_regions(shapes)
    sigs = b"".join(lane_signature(record[co:co + cl]) for (co, cl, _, _) in regions["mats"])
    s1, s2 = fletcher64(check_scale_tail(record, regions))
    entry = sigs + struct.pack(">QQ", s1, s2)
    if len(entry) != ENTRY_BYTES:
        raise AssertionError(len(entry))
    return entry


def append_directory(core: bytes, shapes: list[tuple[int, int]]) -> bytes:
    """core = a make_group_blob output (header T64X5G02, layer offsets at 16 + 8 i). Returns core + directory."""
    if core[:8] != b"T64X5G02" or core[32:48] != b"\0" * 16:
        raise ValueError("unexpected core header")
    layers = struct.unpack_from(">I", core, 8)[0]
    entries = []
    for i in range(layers):
        off, length = struct.unpack_from(">II", core, 16 + 8 * i)
        entries.append(layer_entry(core[off:off + length], shapes))
    dir_off = _align(len(core))
    out = bytearray(core)
    out[32:48] = struct.pack(">II", dir_off, layers) + MAGIC
    out.extend(b"\0" * (dir_off - len(core)))
    for e in entries:
        out.extend(e)
    return bytes(out)
