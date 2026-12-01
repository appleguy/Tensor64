#!/usr/bin/env python3
"""Build a Tensor64 N64 pack for the pinned Pebble-25M / Pebble-10M checkpoint.

Input : the pinned public safetensors (never re-quantized from a derived file)
Output: a big-endian, self-describing container the guest streams from cartridge.

This is asset construction only. It makes no timing, fidelity or hardware claim.
The roundtrip check reports what the quantization actually cost.

Container layout (all integers big-endian, 16-byte aligned sections):

    header   ("T64PBL01", version, geometry, layer pattern, counts, offsets)
    table    (one pb_entry per tensor, in canonical order)
    data     (payloads, 16-byte aligned)

A 2-D weight matrix is stored as
    codes   rows * cols_padded * bits/8       (cols padded up to the group size)
    scales  ceil(cols_padded / group) * rows  (fp16, one per group)
Vectors and small tensors stay fp32. `lm_head.weight` is not stored: the source
ties it to `wte.weight` byte for byte, and the guest reads the head from wte.

Header `flags` low 3 bits hold the uniform width of a single-width pack; 0 means
the widths are per-entry (`bits` in each table entry), as with `--policy`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np

MAGIC = b"T64PBL01"
VERSION = 1
ALIGN = 16

# Layout kinds.
KIND_QUANT = 0
KIND_F32 = 1

# Geometry that the guest asserts; a pack that disagrees is rejected.
GEOMETRY = {
    "25M": dict(d_model=608, d_inner=1216, d_state=128, d_conv=4, mamba_headdim=64,
                attn_heads=8, mlp_hidden=2432, vocab=2048, n_layers=8),
    "10M": dict(d_model=384, d_inner=768, d_state=128, d_conv=4, mamba_headdim=96,
                attn_heads=6, mlp_hidden=1536, vocab=2048, n_layers=8),
}

PINNED_SHA = {
    "25M": "6bf534a800165b6b79e1951a1cf743080f13268c81d0e58957b01d3a28188038",
    # 10M: basically-ai/Pebble-10M @ eebf5dadcf997917c35feb50b3052b3b9f44c0eb, verified against the HF
    # LFS sha256 2026-12-01 (the pin from 34698b819 was garbled in the middle and never matched).
    "10M": "0d51db7dc009f60c0779be502166679d478a58a28aee414e8df2f2e1e035ee89",
}

NAME_MAX = 40


def layer_is_mamba(index: int) -> bool:
    """Pebble block pattern 'mmma|mmma': 6 Mamba2 mixers, 2 attention+MLP blocks."""
    return index % 4 < 3


def canonical_names(geom: dict) -> list[str]:
    """Fixed tensor order the guest indexes by; lm_head is omitted (tied to wte)."""
    names: list[str] = []
    for i in range(geom["n_layers"]):
        if layer_is_mamba(i):
            names += [f"blocks.{i}.ln.weight",
                      f"blocks.{i}.mixer.A_log",
                      f"blocks.{i}.mixer.D",
                      f"blocks.{i}.mixer.conv1d.bias",
                      f"blocks.{i}.mixer.conv1d.weight",
                      f"blocks.{i}.mixer.dt_bias",
                      f"blocks.{i}.mixer.in_proj.weight",
                      f"blocks.{i}.mixer.norm.weight",
                      f"blocks.{i}.mixer.out_proj.weight"]
        else:
            names += [f"blocks.{i}.fc1.weight",
                      f"blocks.{i}.fc2.weight",
                      f"blocks.{i}.ln1.weight",
                      f"blocks.{i}.ln2.weight",
                      f"blocks.{i}.wo.weight",
                      f"blocks.{i}.wqkv.weight"]
    names += ["wte.weight", "lnf.weight"]
    return names


# ---------------------------------------------------------------- safetensors

def read_safetensors(path: Path) -> tuple[dict[str, np.ndarray], dict]:
    raw = path.read_bytes()
    if len(raw) < 8:
        raise ValueError("safetensors too short")
    header_len = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8:8 + header_len])
    meta = header.pop("__metadata__", {}) or {}
    base = 8 + header_len
    out: dict[str, np.ndarray] = {}
    for name, info in header.items():
        dtype = info["dtype"]
        if dtype != "F32":
            raise ValueError(f"{name}: unsupported dtype {dtype} (pinned checkpoint is F32)")
        begin, end = info["data_offsets"]
        if end - begin != int(np.prod(info["shape"])) * 4:
            raise ValueError(f"{name}: payload size does not match shape")
        arr = np.frombuffer(raw[base + begin: base + end], dtype="<f4")
        out[name] = arr.reshape(info["shape"]).astype(np.float64)
    return out, meta


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------- quantization

def quantize(matrix: np.ndarray, bits: int, group: int) -> tuple[bytes, bytes, dict]:
    """Symmetric group quantization along the row (the decode layout the guest reads)."""
    rows, cols = matrix.shape
    if cols % group:
        pad = group - (cols % group)
        matrix = np.concatenate([matrix, np.zeros((rows, pad))], axis=1)
    cols_p = matrix.shape[1]
    groups = cols_p // group
    view = matrix.reshape(rows, groups, group)
    amax = np.max(np.abs(view), axis=2)
    if bits == 8:
        qmax = 127
        levels = 256
    elif bits == 6:
        qmax = 31
        levels = 64
    elif bits == 5:
        qmax = 15
        levels = 32
    elif bits == 4:
        qmax = 7
        levels = 16
    else:
        raise ValueError("bits must be 4, 5, 6 or 8")
    scale = np.where(amax > 0, amax / qmax, 1.0)
    codes = np.rint(view / scale[:, :, None]).astype(np.int64)
    codes = np.clip(codes, -(levels // 2 - 1), qmax)
    # Store scales as fp16; the guest multiplies by 1/1024 after widening. The
    # shift keeps small scales inside fp16 normal range (weights here are ~1e-4..0.05).
    stored = scale.astype(np.float32) * 1024.0
    if not np.all(np.isfinite(stored)) or np.max(stored) > 65000.0:
        raise ValueError("scale out of fp16 range")
    scales = stored.astype(np.float16)
    scales_be = scales.astype(">f2")  # container is big-endian throughout (N64 is BE)

    flat = codes.reshape(rows, cols_p)
    if bits == 8:
        payload = flat.astype(np.int8).tobytes()
    else:
        payload = pack_nbits(flat, bits)
    if not np.array_equal(unpack_nbits(payload, rows, cols_p, bits), flat):
        raise ValueError(f"{bits}-bit pack/unpack roundtrip is not exact")
    deq = (codes.astype(np.float64) * scale[:, :, None]).reshape(rows, cols_p)
    err = np.abs(deq[:, :cols] - matrix[:, :cols])
    info = dict(bits=bits, group=group, cols_padded=cols_p,
                code_bytes=len(payload), scale_bytes=scales_be.nbytes,
                max_abs_err=float(err.max()), mean_abs_err=float(err.mean()),
                rel_err=float(err.max() / (np.abs(matrix[:, :cols]).max() + 1e-30)))
    return payload, scales_be.tobytes(), info


def quantize_from_codes(matrix: np.ndarray, bits: int, group: int, codes_in: np.ndarray,
                        scales_in: np.ndarray) -> tuple[bytes, bytes, dict]:
    """Pack externally chosen signed codes + fp16 scales (e.g. GPTQ) in the same layout as
    quantize(). codes_in: int [rows, cols_padded]; scales_in: float16 [rows, groups] holding
    the real scale. Stored scale = scale * 1024, which is exact in fp16 (power-of-two)."""
    rows, cols = matrix.shape
    cols_p = -(-cols // group) * group
    groups = cols_p // group
    qmax = {8: 127, 6: 31, 5: 15, 4: 7}[bits]
    codes = np.asarray(codes_in).astype(np.int64)
    if codes.shape != (rows, cols_p):
        raise ValueError(f"codes shape {codes.shape} != {(rows, cols_p)}")
    if codes.min() < -qmax or codes.max() > qmax:
        raise ValueError(f"codes outside +-{qmax}")
    sc16 = np.asarray(scales_in, dtype=np.float16)
    if sc16.shape != (rows, groups):
        raise ValueError(f"scales shape {sc16.shape} != {(rows, groups)}")
    stored = (sc16.astype(np.float32) * 1024.0).astype(np.float16)
    if not np.array_equal(stored.astype(np.float32), sc16.astype(np.float32) * 1024.0):
        raise ValueError("scale*1024 is not exact in fp16")
    if not np.all(np.isfinite(stored.astype(np.float32))):
        raise ValueError("scale out of fp16 range")
    scales_be = stored.astype(">f2")
    if bits == 8:
        payload = codes.astype(np.int8).tobytes()
    else:
        payload = pack_nbits(codes, bits)
    if not np.array_equal(unpack_nbits(payload, rows, cols_p, bits), codes):
        raise ValueError(f"{bits}-bit pack/unpack roundtrip is not exact")
    scale = sc16.astype(np.float64)
    deq = (codes.reshape(rows, groups, group) * scale[:, :, None]).reshape(rows, cols_p)
    err = np.abs(deq[:, :cols] - matrix[:, :cols])
    info = dict(bits=bits, group=group, cols_padded=cols_p,
                code_bytes=len(payload), scale_bytes=scales_be.nbytes,
                max_abs_err=float(err.max()), mean_abs_err=float(err.mean()),
                rel_err=float(err.max() / (np.abs(matrix[:, :cols]).max() + 1e-30)),
                source="external codes")
    return payload, scales_be.tobytes(), info


def pack_nbits(codes: np.ndarray, bits: int) -> bytes:
    """Row-major little-endian bit packing; group*cols must land on whole bytes."""
    if bits == 8:
        return codes.astype(np.int8).tobytes()
    if bits == 4:
        if codes.shape[1] % 2:
            raise ValueError("4-bit packing needs even columns")
        lo = codes[:, 0::2].astype(np.uint8) & 0x0F
        hi = codes[:, 1::2].astype(np.uint8) & 0x0F
        return ((hi << 4) | lo).astype(np.uint8).tobytes()
    if bits == 5:
        return pack5(codes)
    if bits == 6:
        return pack6(codes)
    raise ValueError(bits)


def pack5(codes: np.ndarray) -> bytes:
    """8 codes into 5 bytes, LSB-first; 64-code groups are byte-aligned (40 B).

    This is the same bit order as the W5 quality probe's
    ``pack_signed_group64`` (vendored ``wbit_packing.py``), so a 5-bit pack is
    the measured W5 representation, not a new one.
    """
    if codes.shape[1] % 64:
        raise ValueError("5-bit packing needs columns divisible by 64")
    q = codes.reshape(codes.shape[0], -1, 64).astype(np.uint32) & 0x1F
    bits = (q[..., None] >> np.arange(5, dtype=np.uint32)) & 1
    return np.packbits(bits.reshape(codes.shape[0], -1, 320),
                       axis=2, bitorder="little").tobytes()


def unpack_nbits(payload: bytes, rows: int, cols_p: int, bits: int) -> np.ndarray:
    """Inverse of pack_nbits, used as the packer's own roundtrip check."""
    raw = np.frombuffer(payload, dtype=np.uint8)
    if bits == 8:
        return raw.view(np.int8).reshape(rows, cols_p).astype(np.int64)
    if bits == 4:
        b = raw.reshape(rows, -1)
        lo = (b & 0x0F).astype(np.int64)
        hi = ((b >> 4) & 0x0F).astype(np.int64)
        out = np.empty((rows, b.shape[1] * 2), dtype=np.int64)
        out[:, 0::2] = np.where(lo >= 8, lo - 16, lo)
        out[:, 1::2] = np.where(hi >= 8, hi - 16, hi)
        return out
    if bits == 6:
        b = raw.reshape(rows, -1, 3).astype(np.uint32)
        word = b[:, :, 0] | (b[:, :, 1] << 8) | (b[:, :, 2] << 16)
        out = np.empty((rows, word.shape[1] * 4), dtype=np.int64)
        for lane in range(4):
            v = ((word >> (6 * lane)) & 0x3F).astype(np.int64)
            out[:, lane::4] = np.where(v >= 32, v - 64, v)
        return out
    if bits == 5:
        b = raw.reshape(rows, -1, 40)
        bits_arr = np.unpackbits(b, axis=2, bitorder="little").reshape(rows, -1, 64, 5)
        u = (bits_arr.astype(np.int64) << np.arange(5, dtype=np.int64)).sum(axis=-1)
        q = np.where(u >= 16, u - 32, u)
        return q.reshape(rows, cols_p)
    raise ValueError(bits)


def pack6(codes: np.ndarray) -> bytes:
    """4 codes into 3 bytes, little-endian within the group."""
    if codes.shape[1] % 4:
        raise ValueError("6-bit packing needs columns divisible by 4")
    q = codes.reshape(codes.shape[0], -1, 4).astype(np.uint32) & 0x3F
    word = (q[:, :, 0] | (q[:, :, 1] << 6) | (q[:, :, 2] << 12) | (q[:, :, 3] << 18))
    out = np.empty((word.shape[0], word.shape[1] * 3), dtype=np.uint8)
    out[:, 0::3] = word & 0xFF
    out[:, 1::3] = (word >> 8) & 0xFF
    out[:, 2::3] = (word >> 16) & 0xFF
    return out.tobytes()


def quantized_kinds(geom: dict) -> dict[str, int]:
    """Which tensors are big enough to be worth quantizing."""
    quant = {"wte.weight"}
    for i in range(geom["n_layers"]):
        if layer_is_mamba(i):
            quant |= {f"blocks.{i}.mixer.in_proj.weight",
                      f"blocks.{i}.mixer.out_proj.weight"}
        else:
            quant |= {f"blocks.{i}.fc1.weight", f"blocks.{i}.fc2.weight",
                      f"blocks.{i}.wo.weight", f"blocks.{i}.wqkv.weight"}
    return quant


# -------------------------------------------------------------------- build

def build(model: str, source: Path, out: Path, bits: int, group: int,
          verify_sha: bool, quant_bits: dict[str, int] | None = None,
          codes_npz: Path | None = None) -> dict:
    geom = GEOMETRY[model]
    actual_sha = file_sha256(source)
    expected = PINNED_SHA.get(model)
    if verify_sha and expected and actual_sha != expected:
        raise SystemExit(f"checkpoint sha mismatch: {actual_sha} != pinned {expected}")
    tensors, _meta = read_safetensors(source)

    names = canonical_names(geom)
    missing = [n for n in names if n not in tensors]
    if missing:
        raise SystemExit(f"missing from checkpoint: {missing}")
    wte = tensors["wte.weight"]
    if "lm_head.weight" in tensors and not np.array_equal(wte, tensors["lm_head.weight"]):
        raise SystemExit("lm_head is not byte-identical to wte; the tied-head assumption is wrong")

    to_quant = quantized_kinds(geom)
    ext = np.load(codes_npz) if codes_npz else None
    n_ext = 0
    entries = []
    data = bytearray()
    manifest = {"schema": "t64.pebble.pack.v1", "model": model,
                "source_sha256": actual_sha, "geometry": geom,
                "group": group, "default_bits": bits,
                "layer_pattern": ["m" if layer_is_mamba(i) else "a"
                                  for i in range(geom["n_layers"])],
                "lm_head": "tied to wte.weight (not stored)",
                "tensors": {}}

    for tid, name in enumerate(names):
        arr = tensors[name]
        entry = dict(name=name, rows=1, cols=0, cols_padded=0, kind=KIND_F32,
                     code_off=0, code_bytes=0, scale_off=0, scale_bytes=0,
                     f32_off=0, f32_bytes=0, bits=0)
        if name in to_quant:
            if arr.ndim != 2:
                raise SystemExit(f"{name}: expected 2-D")
            b = (quant_bits or {}).get(name, bits)
            if ext is not None and f"{name}::codes" in ext:
                if int(ext[f"{name}::bits"]) != b:
                    raise SystemExit(f"{name}: --codes bits {int(ext[f'{name}::bits'])} != {b}")
                codes, scales, info = quantize_from_codes(arr, b, group, ext[f"{name}::codes"],
                                                          ext[f"{name}::scales"])
                n_ext += 1
            else:
                codes, scales, info = quantize(arr, b, group)
            while len(data) % ALIGN:
                data.append(0)
            entry.update(kind=KIND_QUANT, rows=arr.shape[0], cols=arr.shape[1],
                         cols_padded=info["cols_padded"],
                         code_off=len(data), code_bytes=len(codes), bits=b)
            data += codes
            while len(data) % ALIGN:
                data.append(0)
            entry.update(scale_off=len(data), scale_bytes=len(scales))
            data += scales
            manifest["tensors"][name] = {**info, "shape": list(arr.shape),
                                         "code_sha256": hashlib.sha256(codes).hexdigest(),
                                         "scale_sha256": hashlib.sha256(scales).hexdigest()}
        else:
            flat = np.ascontiguousarray(arr, dtype=">f4").tobytes()
            while len(data) % ALIGN:
                data.append(0)
            entry.update(kind=KIND_F32, rows=1, cols=int(arr.size),
                         cols_padded=int(arr.size),
                         f32_off=len(data), f32_bytes=len(flat))
            data += flat
            manifest["tensors"][name] = {"shape": list(arr.shape),
                                         "sha256": hashlib.sha256(flat).hexdigest()}
        entries.append(entry)

    quant = [v for v in manifest["tensors"].values() if "bits" in v]
    hist: dict[int, int] = {}
    for v in quant:
        hist[v["bits"]] = hist.get(v["bits"], 0) + v["code_bytes"]
    manifest["quantized"] = {
        "tensors": len(quant),
        "code_bytes": sum(v["code_bytes"] for v in quant),
        "scale_bytes": sum(v["scale_bytes"] for v in quant),
        "payload_bytes": sum(v["code_bytes"] + v["scale_bytes"] for v in quant),
        "code_bytes_by_width": {str(k): hist[k] for k in sorted(hist)},
    }
    if quant_bits:
        manifest["bits_by_matrix"] = dict(sorted(quant_bits.items()))

    table = bytearray()
    for e in entries:
        nm = e["name"].encode("ascii")
        if len(nm) > NAME_MAX:
            raise SystemExit(f"name too long: {e['name']}")
        table += nm.ljust(NAME_MAX, b"\0")
        table += struct.pack(">IIIIIIIIII", e["rows"], e["cols"], e["cols_padded"],
                             e["kind"], e["code_off"], e["code_bytes"],
                             e["scale_off"], e["scale_bytes"], e["f32_off"],
                             e["f32_bytes"])
        table += struct.pack(">I", e["bits"])

    header_len = 80
    table_off = header_len
    data_off = table_off + len(table)
    while data_off % ALIGN:
        data_off += 1

    mask = 0
    for i in range(geom["n_layers"]):
        if not layer_is_mamba(i):
            mask |= 1 << i

    header = MAGIC
    header += struct.pack(">I", VERSION)
    header += struct.pack(">IIIIIIIIII", geom["d_model"], geom["d_inner"], geom["d_state"],
                          geom["d_conv"], geom["mamba_headdim"], geom["attn_heads"],
                          geom["mlp_hidden"], geom["vocab"], geom["n_layers"], mask)
    header += struct.pack(">IIIII", len(entries), table_off, data_off, group,
                          0 if quant_bits else (bits & 7))
    header += struct.pack(">I", 0)  # reserved
    if len(header) > header_len:
        raise SystemExit(f"header is {len(header)} bytes, exceeds {header_len}")
    header += b"\0" * (header_len - len(header))

    blob = bytearray(header)
    blob += table
    blob += b"\0" * (data_off - len(blob))
    blob += data
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(bytes(blob))

    manifest["external_codes"] = {"npz": str(codes_npz) if codes_npz else None,
                                  "matrices": n_ext}
    manifest["pack"] = {"path": str(out), "bytes": len(blob),
                        "sha256": hashlib.sha256(bytes(blob)).hexdigest(),
                        "data_bytes": len(data), "tensor_count": len(entries)}
    return manifest


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=sorted(GEOMETRY), required=True)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--bits", type=int, choices=(4, 5, 6, 8), default=8)
    ap.add_argument("--group", type=int, default=64)
    ap.add_argument("--policy", type=Path, default=None,
                    help="JSON receipt with bits_by_matrix (e.g. PEBBLE25_POLICY_DECISION.json)")
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--codes", type=Path, default=None,
                    help="npz with <name>::codes/::scales/::bits per matrix (e.g. GPTQ from "
                         "scripts/pebble_gptq_codes.py); those matrices skip round-to-nearest")
    ap.add_argument("--no-sha-check", action="store_true")
    args = ap.parse_args()

    if args.group % 64 or args.group < 64:
        raise SystemExit("group must be a multiple of 64 for 5/6-bit packing density")

    quant_bits = None
    if args.policy:
        doc = json.loads(args.policy.read_text())
        quant_bits = doc.get("bits_by_matrix")
        if quant_bits is None:
            quant_bits = doc.get("adopted_policy_numbers", {}).get("bits_by_matrix")
        if not isinstance(quant_bits, dict) or not quant_bits:
            raise SystemExit(f"{args.policy}: no bits_by_matrix mapping found")
        bad = {n: b for n, b in quant_bits.items() if b not in (4, 5, 6, 8)}
        if bad:
            raise SystemExit(f"{args.policy}: unsupported widths {bad}")
        quantized = quantized_kinds(GEOMETRY[args.model])
        unknown = sorted(set(quant_bits) - quantized)
        if unknown:
            raise SystemExit(f"{args.policy}: names not quantized by this packer: {unknown}")

    manifest = build(args.model, args.source, args.out, args.bits, args.group,
                     not args.no_sha_check, quant_bits=quant_bits, codes_npz=args.codes)
    mp = args.manifest or args.out.with_suffix(".manifest.json")
    mp.write_text(json.dumps(manifest, indent=1) + "\n")

    q = [v for k, v in manifest["tensors"].items() if "bits" in v]
    worst = max(q, key=lambda v: v["rel_err"]) if q else None
    print(f"pack      {manifest['pack']['path']}")
    print(f"bytes     {manifest['pack']['bytes']:,}")
    print(f"sha256    {manifest['pack']['sha256']}")
    print(f"tensors   {manifest['pack']['tensor_count']} ({len(q)} quantized)")
    qs = manifest["quantized"]
    print(f"quantized {qs['payload_bytes']:,} B = {qs['code_bytes']:,} code + {qs['scale_bytes']:,} scales")
    print("widths    " + ", ".join(f"{k}b:{v:,}" for k, v in qs["code_bytes_by_width"].items()))
    if worst:
        print(f"worst q   {worst['rel_err']:.3e} rel ({worst['bits']}-bit g{worst['group']})")
    print(f"manifest  {mp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
