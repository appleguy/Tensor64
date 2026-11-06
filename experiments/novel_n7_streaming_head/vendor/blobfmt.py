"""Shared constants/parsing for the e2e decoder v1 weight blob (T64E2E01).

Layout (big-endian): 8-byte magic, u32 n_entries, u32 reserved, then n_entries
x (u32 offset, u32 size) from byte 16; payload sections are 64-byte aligned.
Entry order is fixed (see ENTRY_NAMES) so the N64 ROM needs no name lookup.
Tile format is Sol's resident_block_rsp_v2 format: 8x64 tiles, tile index
group*(rows/8)+row/8, 256 code bytes/tile (BE u16 words, 4 nibbles of
code+8), one BE signed Q0.15 scale per tile.
"""
from __future__ import annotations
import os
import struct
import numpy as np

MAGIC = b"T64E2E01"
MAGIC_V1 = b"T64E2E01"
MAGIC_V2 = b"T64E2E02"
# Shape knobs for config-only retargeting (must match -DE_F_CFG / -DE_LOOPS_CFG of the ROM build).
F = int(os.environ.get("T64_E2E_F", "1024")); LOOPS = int(os.environ.get("T64_E2E_LOOPS", "4"))
D, NH, NKV, HD, CTX, VOCAB, LAYERS = 512, 8, 2, 64, 128, 8192, 3
HEAD_RANK = 128
assert F % 64 == 0 and F % 8 == 0 and LOOPS >= 1
STEPS = LAYERS * LOOPS
MATS = ("wq", "wk", "wv", "wo", "wg", "wu", "wd")
MAT_SHAPE = {"wq": (512, 512), "wk": (128, 512), "wv": (128, 512), "wo": (512, 512),
             "wg": (F, 512), "wu": (F, 512), "wd": (512, F)}
ENTRY_NAMES_V1 = ([f"L{l}.{m}.{part}" for l in range(LAYERS) for m in MATS for part in ("codes", "scales")]
                  + ["emb.codes", "emb.scales", "attn_norm", "ffn_norm", "final_norm", "step_embed",
                     "rope_cos", "rope_sin"])
ENTRY_NAMES = ENTRY_NAMES_V1

ENTRY_NAMES_V2 = ([f"L{l}.{m}.{part}" for l in range(LAYERS) for m in MATS for part in ("codes", "scales")]
                  + ["emb.codes", "emb.scales", "head_a.codes", "head_a.scales", "head_b.codes", "head_b.scales",
                     "engram_k_proj.codes", "engram_k_proj.scales", "engram_v_proj.codes", "engram_v_proj.scales",
                     "attn_norm", "ffn_norm", "final_norm", "step_embed", "rope_cos", "rope_sin",
                     "engram_h_norm", "engram_k_norm"])
HEADER_BYTES = 1024


def code_bytes(r, c): return r * c // 2
def scale_bytes(r, c): return r * c // 256


def pack_tiles(codes: np.ndarray, scale_q15: np.ndarray):
    """codes: int array [rows, cols] in [-8,7]; scale_q15: [rows//8, cols//64] ints 1..32767."""
    rows, cols = codes.shape
    nib = (codes.astype(np.int64) + 8).astype(np.uint16)
    assert nib.min() >= 0 and nib.max() <= 15
    g = cols // 64
    # [r8, lane, G, j, k] -> word[G, r8, j, lane]
    a = nib.reshape(rows // 8, 8, g, 16, 4)
    word = np.zeros((g, rows // 8, 16, 8), dtype=np.uint16)
    for k in range(4):
        word |= (a[..., k].transpose(2, 0, 3, 1) << (4 * k)).astype(np.uint16)
    code_blob = word.astype(">u2").tobytes()
    sc = scale_q15.T.astype(">u2").tobytes()  # [G, r8]
    assert len(code_blob) == code_bytes(rows, cols) and len(sc) == scale_bytes(rows, cols)
    return code_blob, sc


def unpack_tiles(code_blob: bytes, scale_blob: bytes, rows: int, cols: int):
    """Inverse of pack_tiles -> (codes int8 [rows, cols], scale_q15 int64 [rows//8, G])."""
    g = cols // 64
    word = np.frombuffer(code_blob, dtype=">u2").reshape(g, rows // 8, 16, 8).astype(np.uint16)
    codes = np.zeros((rows // 8, 8, g, 16, 4), dtype=np.int8)
    for k in range(4):
        n = ((word >> (4 * k)) & 15).astype(np.int8) - 8  # [G, r8, j, lane]
        codes[..., k] = n.transpose(1, 3, 0, 2)
    scales = np.frombuffer(scale_blob, dtype=">u2").reshape(g, rows // 8).T.astype(np.int64)
    return codes.reshape(rows, cols), scales


def parse_blob(blob: bytes):
    magic = blob[:8]
    if magic == MAGIC_V1:
        names = ENTRY_NAMES_V1
    elif magic == MAGIC_V2:
        names = ENTRY_NAMES_V2
    else:
        raise ValueError(f"bad magic: {magic}")
    n, _ = struct.unpack(">II", blob[8:16])
    if n != len(names):
        raise ValueError(f"entry count mismatch: {n} != {len(names)}")
    out = {}
    for i, name in enumerate(names):
        off, size = struct.unpack(">II", blob[16 + 8 * i:24 + 8 * i])
        out[name] = (off, size)
    return out
