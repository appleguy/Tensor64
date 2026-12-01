#!/usr/bin/env python3
"""NumPy reference over a built T64PBL01 pack: the parity oracle for the C core.

Reads the pack bytes (never the source checkpoint), dequantizes exactly as the
guest decodes, rebuilds the reference-orientation tensors, and runs the
incremental decoder from pebble_ref.py in float64. Writes fp32 logits so the
C harness output can be compared value for value.

HOST evidence only: this says the two implementations agree, nothing about the
console or about fidelity to the original fp32 checkpoint.
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/Volumes/NVM/AI_Agent_Runtime/web-runs/t64-pebble-realckpt-20261124")

MAGIC = b"T64PBL01"
NAME_MAX = 40
ENTRY_BYTES = NAME_MAX + 44


def read_pack(path: Path):
    raw = path.read_bytes()
    if raw[:8] != MAGIC:
        raise SystemExit("bad magic")
    (version,) = struct.unpack_from(">I", raw, 8)
    if version != 1:
        raise SystemExit(f"bad version {version}")
    (d_model, d_inner, d_state, d_conv, mamba_headdim, attn_heads, mlp_hidden,
     vocab, n_layers, attn_mask) = struct.unpack_from(">10I", raw, 12)
    (tensor_count, table_off, data_off, group, flags) = struct.unpack_from(">5I", raw, 52)
    entries = []
    for i in range(tensor_count):
        base = table_off + i * ENTRY_BYTES
        name = raw[base:base + NAME_MAX].split(b"\0")[0].decode()
        (rows, cols, cols_padded, kind, code_off, code_bytes, scale_off,
         scale_bytes, f32_off, f32_bytes) = struct.unpack_from(">10I", raw, base + NAME_MAX)
        (bits,) = struct.unpack_from(">I", raw, base + NAME_MAX + 40)
        entries.append(dict(name=name, rows=rows, cols=cols, cols_padded=cols_padded,
                            kind=kind, code_off=code_off, code_bytes=code_bytes,
                            scale_off=scale_off, scale_bytes=scale_bytes,
                            f32_off=f32_off, f32_bytes=f32_bytes, bits=bits))
    header = dict(d_model=d_model, d_inner=d_inner, d_state=d_state, d_conv=d_conv,
                  mamba_headdim=mamba_headdim, attn_heads=attn_heads,
                  mlp_hidden=mlp_hidden, vocab=vocab, n_layers=n_layers,
                  attn_mask=attn_mask, group=group, table_off=table_off,
                  data_off=data_off, flags=flags)
    return raw, header, entries


def unpack_codes(payload: np.ndarray, bits: int) -> np.ndarray:
    if bits == 8:
        return payload.view(np.int8).astype(np.float64)
    raise SystemExit(f"bits {bits} not handled yet")


def dequantize(raw: bytes, h: dict, e: dict) -> np.ndarray:
    rows, cols, pad = e["rows"], e["cols"], e["cols_padded"]
    group = h["group"]
    groups = pad // group
    row_codes = (pad * e["bits"] + 7) // 8
    codes = np.frombuffer(raw, dtype=np.uint8, count=e["code_bytes"],
                          offset=h["data_off"] + e["code_off"])
    scales = np.frombuffer(raw, dtype=">f2", count=e["scale_bytes"] // 2,
                           offset=h["data_off"] + e["scale_off"]).astype(np.float64)
    codes = codes.reshape(rows, row_codes)
    scales = scales.reshape(rows, groups) * (1.0 / 1024.0)
    if e["bits"] == 8:
        q = codes.view(np.int8).astype(np.float64)
    elif e["bits"] == 6:
        b = codes.reshape(rows, -1, 3).astype(np.uint32)
        word = b[:, :, 0] | (b[:, :, 1] << 8) | (b[:, :, 2] << 16)
        q = np.empty((rows, word.shape[1] * 4), dtype=np.float64)
        for lane in range(4):
            v = ((word >> (6 * lane)) & 0x3F).astype(np.int64)
            q[:, lane::4] = np.where(v >= 32, v - 64, v)
    elif e["bits"] == 5:
        b = codes.reshape(rows, groups, 40)
        bits = np.unpackbits(b, axis=2, bitorder="little").reshape(rows, groups, 64, 5)
        u = (bits.astype(np.int64) << np.arange(5, dtype=np.int64)).sum(axis=-1)
        q = np.where(u >= 16, u - 32, u).astype(np.float64).reshape(rows, pad)
    elif e["bits"] == 4:
        lo = (codes & 0x0F).astype(np.int64)
        hi = ((codes >> 4) & 0x0F).astype(np.int64)
        q = np.empty((rows, codes.shape[1] * 2), dtype=np.float64)
        q[:, 0::2] = np.where(lo >= 8, lo - 16, lo)
        q[:, 1::2] = np.where(hi >= 8, hi - 16, hi)
    else:
        raise SystemExit(f"bits {e['bits']}")
    q = q[:, :pad].reshape(rows, groups, group) * scales[:, :, None]
    return q.reshape(rows, pad)[:, :cols]


def load_tensors(path: Path, manifest: Path | None):
    raw, h, entries = read_pack(path)
    shapes = {}
    if manifest and manifest.exists():
        shapes = {k: v.get("shape") for k, v in json.loads(manifest.read_text())["tensors"].items()}
    out = {}
    for e in entries:
        if e["kind"] == 0:
            out[e["name"]] = dequantize(raw, h, e)
        else:
            flat = np.frombuffer(raw, dtype=">f4", count=e["f32_bytes"] // 4,
                                 offset=h["data_off"] + e["f32_off"]).astype(np.float64)
            shp = shapes.get(e["name"])
            out[e["name"]] = flat.reshape(shp) if shp else flat
    return h, out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--model", choices=("25M", "10M"), required=True)
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    h, tensors = load_tensors(args.pack, args.manifest)
    from tensor_adapter import import_tensors  # lazy: only the parity oracle needs it
    model = import_tensors(tensors, args.model)
    ids = [int(t) for t in args.tokens.split(",") if t != ""]
    fwd = model.forward_incremental(np.asarray(ids, dtype=np.int64))
    logits = np.asarray(fwd.logits, dtype=np.float32)
    args.out.write_bytes(logits.tobytes())
    argmax = [int(np.argmax(row)) for row in logits]
    print(json.dumps({"positions": len(ids), "argmax": argmax,
                      "logit0": [float(row[0]) for row in logits],
                      "logit_max": [float(row.max()) for row in logits]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
