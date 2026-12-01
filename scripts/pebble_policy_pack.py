#!/usr/bin/env python3
"""Build a policy-shaped T64PBL01 pack from an existing pack (host-side only).

The adopted Pebble-25M policy (lambda=0.01) mixes 4/5/6-bit matrices and is
18,361,720 B of quantized payload. The real pack must be built from the pinned
FP32 checkpoint with::

    python3 scripts/build_pebble_pack.py --model 25M --source <ckpt.safetensors> \
        --out pack.t64p --policy PEBBLE25_POLICY_DECISION.json

When the checkpoint is not mounted (Studio-only work), this script dequantizes
an existing pack (the staged W6 pack is enough), writes a temporary F32
safetensors, and rebuilds at the policy's per-matrix widths. The result has the
policy's exact byte count and decode widths, but it compounds the source pack's
quantization: label it *policy-shaped*, not the adopted quality pack.

No N64, console, SC64, GPU or timing claim. Host CPU asset construction only.
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import build_pebble_pack as bp  # noqa: E402
import pebble_pack_ref as ref  # noqa: E402


def write_safetensors(path: Path, tensors: dict[str, np.ndarray]) -> None:
    header: dict[str, dict] = {}
    blobs: list[bytes] = []
    off = 0
    for name, arr in tensors.items():
        a = np.ascontiguousarray(arr, dtype="<f4")
        header[name] = {"dtype": "F32", "shape": list(a.shape),
                        "data_offsets": [off, off + a.nbytes]}
        blobs.append(a.tobytes())
        off += a.nbytes
    js = json.dumps(header, separators=(",", ":")).encode()
    js += b" " * ((-len(js)) % 8)
    path.write_bytes(struct.pack("<Q", len(js)) + js + b"".join(blobs))


def policy_bits(path: Path) -> dict[str, int]:
    doc = json.loads(path.read_text())
    bits = doc.get("bits_by_matrix")
    if bits is None:
        bits = doc.get("adopted_policy_numbers", {}).get("bits_by_matrix")
    if not isinstance(bits, dict) or not bits:
        raise SystemExit(f"{path}: no bits_by_matrix mapping found")
    return {str(k): int(v) for k, v in bits.items()}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source-pack", type=Path, required=True)
    ap.add_argument("--policy", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--model", choices=sorted(bp.GEOMETRY), default="25M")
    ap.add_argument("--group", type=int, default=64)
    ap.add_argument("--default-bits", type=int, choices=(4, 5, 6, 8), default=6)
    args = ap.parse_args()

    bits_by_matrix = policy_bits(args.policy)
    raw, h, entries = ref.read_pack(args.source_pack)
    tensors: dict[str, np.ndarray] = {}
    for e in entries:
        if e["kind"] == 0:
            tensors[e["name"]] = ref.dequantize(raw, h, e)
        else:
            flat = np.frombuffer(raw, dtype=">f4", count=e["f32_bytes"] // 4,
                                 offset=h["data_off"] + e["f32_off"]).astype(np.float64)
            tensors[e["name"]] = flat
    missing = sorted(set(bits_by_matrix) - set(tensors))
    if missing:
        raise SystemExit(f"policy names absent from source pack: {missing}")

    tmp = args.out.with_suffix(".source.safetensors")
    write_safetensors(tmp, tensors)
    manifest = bp.build(args.model, tmp, args.out, args.default_bits, args.group,
                        verify_sha=False, quant_bits=bits_by_matrix)
    mp = args.manifest or args.out.with_suffix(".manifest.json")
    mp.write_text(json.dumps(manifest, indent=1) + "\n")

    q = manifest["quantized"]
    print(f"source    {args.source_pack} ({len(raw):,} B)")
    print(f"policy    {args.policy}")
    print(f"pack      {args.out} ({manifest['pack']['bytes']:,} B)")
    print(f"sha256    {manifest['pack']['sha256']}")
    print(f"quantized {q['payload_bytes']:,} B = {q['code_bytes']:,} code + {q['scale_bytes']:,} scales")
    print("widths    " + ", ".join(f"{k}b:{v:,}" for k, v in q["code_bytes_by_width"].items()))
    print(f"manifest  {mp}")
    print(f"NOTE      policy-shaped from {args.source_pack.name}; not the FP32-checkpoint pack")
    return 0


if __name__ == "__main__":
    sys.exit(main())
