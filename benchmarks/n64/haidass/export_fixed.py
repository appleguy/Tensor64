#!/usr/bin/env python3
"""Pack haidass-f32.bin into the file haidass_fixed.c reads.

Run on flux (needs the llama.cpp libggml-base.so for Q4_K):
  python3 export_fixed.py [BIG_DIR] [--console]
BIG_DIR holds haidass-f32.bin and build/q4fold.marshal (from build_fixed.py).
--console writes big-endian values, leaves out the float32 tensors and names
the file haidass-fixed-n64.bin; otherwise haidass-fixed.bin (little-endian).

Layout: sector 0 "HDF1", block count; from sector 1 one 32-byte entry per block
id (name[16], int32 layer, uint32 first sector, uint32 bytes, 0); then the
blocks, each on a 512-byte sector, in the order one token reads them.
"""
import ctypes
import marshal
import os
import re
import struct
import sys
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
GGML = "/mnt/d/t64/home-migrated-20261216/src/llama-flux/build-flux/bin/libggml-base.so"
LAYERS, HIDDEN, VOCAB, RANK = 31, 512, 36864, 64
TILE = 1184
B_NGIDX, B_NORM, B_PROJF, B_PROJ8, B_EMBF = 0, 1, 2, 3, 4
EMB_CHUNKS, BI_PAGES, TRI_PAGES, TAB_CHUNKS = 144, 412, 46, 916
B_EMB8 = B_EMBF + EMB_CHUNKS
B_BI = B_EMB8 + EMB_CHUNKS
B_TRI = B_BI + BI_PAGES
B_TABF = B_TRI + TRI_PAGES
B_TAB8 = B_TABF + TAB_CHUNKS
B_LAYER = B_TAB8 + TAB_CHUNKS
L_SMALL, L_QKV, L_O, L_GATE, L_DOWN, L_COUNT = 0, 1, 25, 33, 85, 109
BLOCKS = B_LAYER + LAYERS * L_COUNT


def small_block(parts, console):
    """struct small in haidass_fixed.c: gates and canon in 8 bits, norms in 16."""
    order = ">" if console else "<"
    *norms, canon, gate, mix = [np.asarray(p, np.float64).ravel() for p in parts]

    def codes(x, limit):                       # the last axis shares a scale
        scale = np.maximum(np.abs(x).max(-1, keepdims=True) / limit, 1e-30)
        return np.rint(x / scale).astype(np.int64), scale[..., 0]
    gate, gate_scale = codes(gate.reshape(8, HIDDEN), 127)
    canon, canon_scale = codes(canon.reshape(-1, 3).T.reshape(3, 24, 64), 127)
    norms = [codes(n, 32767) for n in norms]
    raw = b"".join([
        gate.reshape(8, 8, 64).transpose(1, 2, 0).astype(np.int8).tobytes(),
        canon.astype(np.int8).tobytes(),
        np.concatenate([n[0] for n in norms]).astype(order + "i2").tobytes(),
        np.concatenate([gate_scale, canon_scale.ravel(), [n[1] for n in norms], mix]).astype(order + "f4").tobytes()])
    assert len(raw) == 11320 + 32, len(raw)
    return raw


def tiles(q):
    """(tiles, 8 rows, 144) Q4_K blocks -> (tiles, 1184); encode_tile("q4") vectorised."""
    n = q.shape[0]
    out = np.zeros((n, TILE), np.uint8)
    j = np.arange(0, 256, 2)
    pos = 16 + (j // 64) * 32 + j % 32
    shift = (4 * (j // 32 % 2)).astype(np.uint8)
    lo = (q[:, :, pos] >> shift) & 15
    hi = (q[:, :, pos + 1] >> shift) & 15
    nibbles = lo | (hi << 4)                                  # (n, lane, 128)
    out[:, (4 * j[:, None] + np.arange(8)).ravel()] = nibbles.transpose(0, 2, 1).reshape(n, -1)
    head = q[:, :, :16].astype(np.uint8)
    b4, b8, high = head[:, :, 4:8], head[:, :, 8:12], head[:, :, 12:16]
    sc = np.concatenate([b4 & 63, (high & 15) | ((b4 >> 6) << 4)], axis=2)
    mn = np.concatenate([b8 & 63, (high >> 4) | ((b8 >> 6) << 4)], axis=2)
    out[:, 1024:1088] = sc.transpose(0, 2, 1).reshape(n, 64)
    out[:, 1088:1152] = mn.transpose(0, 2, 1).reshape(n, 64)
    out[:, 1152:1168] = head[:, :, [1, 0]].reshape(n, 16)
    out[:, 1168:1184] = head[:, :, [3, 2]].reshape(n, 16)
    return out


def quantize(lib, matrix):
    """rows x cols float32 -> rows x cols/256 x 144 bytes of Q4_K."""
    rows, cols = matrix.shape
    a = np.ascontiguousarray(matrix, np.float32)
    out = np.zeros((rows, cols // 256, 144), np.uint8)
    got = lib.ggml_quantize_chunk(12, a.ctypes.data, out.ctypes.data, 0, rows, cols, None)
    assert got == out.nbytes, (got, out.nbytes)
    return out


def bands(q, fold_band):
    """Folded 64-row bands: slab 0 rows 0-63 (8 tiles), slab 1 rows 0-63, ..."""
    rows, slabs, _ = q.shape
    for start in range(0, rows, 64):
        block = q[start:start + 64].transpose(1, 0, 2).reshape(slabs * 8, 8, 144)
        yield fold_band(tiles(block).tobytes())[0]


def int8_rows(a):
    scale = np.abs(a).max(axis=1) / np.float32(127)
    code = np.rint(a / np.where(scale > 0, scale, 1)[:, None]).astype(np.int8)
    return code, scale.astype(np.float32)


def main():
    console = "--console" in sys.argv
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    big = args[0] if args else "/mnt/d/t64/haidass-n64-20261230"
    e = ">" if console else "<"
    lib = ctypes.CDLL(GGML)
    lib.ggml_quantize_chunk.restype = ctypes.c_size_t
    lib.ggml_quantize_chunk.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                                        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
                                        ctypes.c_void_p]
    fold = types.ModuleType("q4_fold")
    with open(os.path.join(big, "build/q4fold.marshal"), "rb") as f:
        exec(marshal.load(f), fold.__dict__)

    with open(os.path.join(HERE, "weights.h")) as f:
        table = {m[0]: (int(m[1]), int(m[2]), int(m[3])) for m in
                 re.findall(r'\{"([^"]+)", (\d+)U, (\d+)U, (\d+)U\}', f.read())}
    data = np.memmap(os.path.join(big, "haidass-f32.bin"), np.uint8, "r")

    def tensor(name, dtype="<f4"):
        off, count, size = table["model." + name]
        return np.frombuffer(data, dtype, count, off)

    def fl(a):
        return np.ascontiguousarray(a).astype(e + "f4").tobytes()

    entries = [(b"", -1, 0, 0)] * BLOCKS
    first = 1 + (32 * BLOCKS + 511) // 512
    name_of = "haidass-fixed-n64.bin" if console else "haidass-fixed.bin"
    out = open(os.path.join(big, name_of), "wb")
    out.seek(first * 512)

    def put(block, name, layer, payload):
        sector = out.tell() // 512
        out.write(payload)
        out.write(bytes(-len(payload) % 512))
        entries[block] = (name.encode(), layer, sector, len(payload))

    embed = tensor("embed_tokens.weight").reshape(VOCAB, HIDDEN)

    def embedding_chunks():
        for c in range(EMB_CHUNKS):
            part = embed[256 * c:256 * c + 256]
            code, scale = int8_rows(part)
            put(B_EMB8 + c, "out_i8", -1, code.tobytes() + fl(scale))
            if not console:
                put(B_EMBF + c, "out_f32", -1, fl(part))

    def ngram():
        index = []
        for base, stem, pages in ((B_BI, "bigram", BI_PAGES), (B_TRI, "trigram", TRI_PAGES)):
            keys = tensor(f"ngram.{stem}_keys", "<i8")
            rows = tensor(f"ngram.{stem}_rows", "<i8")
            assert np.all(np.diff(keys) > 0) and (len(keys) + 511) // 512 == pages
            for p in range(pages):
                k = np.zeros(512, e + "i8")
                r = np.zeros(512, e + "i4")
                part = keys[512 * p:512 * p + 512]
                k[:len(part)] = part
                r[:len(part)] = rows[512 * p:512 * p + 512]
                put(base + p, "ng_keys", -1, k.tobytes() + r.tobytes())
                index.append(int(part[0]))
        put(B_NGIDX, "ng_index", -1, np.array(index, e + "i8").tobytes())
        tab = tensor("ngram.table").reshape(-1, RANK)
        assert (len(tab) + 255) // 256 == TAB_CHUNKS
        for c in range(TAB_CHUNKS):
            part = np.zeros((256, RANK), np.float32)
            part[:len(tab[256 * c:256 * c + 256])] = tab[256 * c:256 * c + 256]
            code, scale = int8_rows(part)
            put(B_TAB8 + c, "ng_rows_i8", -1, code.tobytes() + fl(scale))
            if not console:
                put(B_TABF + c, "ng_rows_f32", -1, fl(part))
        proj = tensor("ngram.proj").reshape(HIDDEN, RANK)
        code, scale = int8_rows(proj)
        put(B_PROJ8, "ng_proj_i8", 2, code.tobytes() + fl(scale))
        if not console:
            put(B_PROJF, "ng_proj_f32", 2, fl(proj))

    embedding_chunks()
    for layer in range(LAYERS):
        if layer == 2:
            ngram()
        base = B_LAYER + layer * L_COUNT
        pre = f"layers.{layer}."

        def small_part(suffix):
            if layer == 0 and suffix == "self_attn.value_mix":
                return np.zeros(2, np.float32)
            return tensor(pre + suffix)

        put(base + L_SMALL, "small", layer, small_block([small_part(s) for s in (
            "input_layernorm.weight", "self_attn.q_norm.weight", "self_attn.k_norm.weight",
            "post_attention_layernorm.weight", "self_attn.canon", "self_attn.w_gate.weight",
            "self_attn.value_mix")], console))
        for offset, name, suffix, rows in (
                (L_QKV, "qkv", "self_attn.qkv_proj.weight", 1536),
                (L_O, "o", "self_attn.o_proj.weight", 512),
                (L_GATE, "gate_up", "mlp.gate_up_proj.weight", 3328)):
            q = quantize(lib, tensor(pre + suffix).reshape(rows, HIDDEN))
            for i, band in enumerate(bands(q, fold.fold_band)):
                put(base + offset + i, name, layer, band)
        down = np.zeros((512, 1792), np.float32)
        down[:, :1664] = tensor(pre + "mlp.down_proj.weight").reshape(512, 1664)
        slices = [list(bands(quantize(lib, down[:, a:b]), fold.fold_band))
                  for a, b in ((0, 512), (512, 1024), (1024, 1792))]
        for i in range(8):
            for s in range(3):
                put(base + L_DOWN + 3 * i + s, "down", layer, slices[s][i])
        print(f"layer {layer}", flush=True)
    put(B_NORM, "norm", -1, fl(tensor("norm.weight")))
    end = out.tell()
    out.seek(0)
    out.write(b"HDF1" + struct.pack(e + "I", BLOCKS))
    out.seek(512)
    for name, layer, sector, size in entries:
        out.write(struct.pack(e + "16siIII", name, layer, sector, size, 0))
    out.close()
    print(f"wrote {os.path.join(big, name_of)} ({end} bytes, {BLOCKS} block ids)")


if __name__ == "__main__":
    main()
