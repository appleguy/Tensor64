#!/usr/bin/env python3
"""Prove Q5_0 -> Q8_0 bit-identity for every Q5_0 tensor in a GGUF.

Uses the official gguf package:
  - GGUFReader for tensor metadata and raw block bytes
  - gguf.quants.dequantize for both Q5_0 and constructed Q8_0 blocks

Conversion rule: copy the Q5_0 fp16 scale bytes unchanged, decode the 32
5-bit unsigned codes (0..31) per block, subtract 16, store them as the 32
signed int8 codes of one Q8_0 block.  Decoded float32 values must match
bit-for-bit (compare uint32 bit patterns, not approximate equality).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import gguf
from gguf import GGMLQuantizationType, GGML_QUANT_SIZES


def convert_blocks(q5: np.ndarray) -> np.ndarray:
    """q5: (nblocks, 22) uint8 Q5_0 blocks -> (nblocks, 34) uint8 Q8_0 blocks."""
    n = q5.shape[0]
    d = q5[:, 0:2]
    qh = q5[:, 2:6].copy().view(np.uint32).reshape(n, 1)
    shifts = np.arange(32, dtype=np.uint32).reshape(1, 32)
    high = ((qh >> shifts) & np.uint32(1)).astype(np.uint8)
    qs = q5[:, 6:22].reshape(n, 1, 1, 16)
    low_nib = qs >> np.array([0, 4], dtype=np.uint8).reshape(1, 1, 2, 1)
    low = (low_nib & np.uint8(0x0F)).reshape(n, 32)
    codes = (low | (high << np.uint8(4))).astype(np.int8) - np.int8(16)
    return np.concatenate([d, codes.astype(np.int8).view(np.uint8)], axis=1)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf_path")
    ap.add_argument("out_json")
    args = ap.parse_args()
    path = Path(args.gguf_path)
    reader = gguf.GGUFReader(path)
    q5_size = GGML_QUANT_SIZES[GGMLQuantizationType.Q5_0]
    q8_size = GGML_QUANT_SIZES[GGMLQuantizationType.Q8_0]
    assert q5_size == (32, 22) and q8_size == (32, 34)
    q5_tensors = [t for t in reader.tensors if t.tensor_type == GGMLQuantizationType.Q5_0]
    report = {
        "input": str(path),
        "file_size": len(reader.data),
        "q5_0_tensors": len(q5_tensors),
        "conversion": "same fp16 scale bytes; 32 codes q-16 stored as int8 Q8_0 codes",
        "tensors": [],
    }
    total_elements = 0
    total_bits = 0
    exceptions = []
    for t in q5_tensors:
        elems = int(np.prod([int(x) for x in t.shape]))
        nblocks = elems // 32
        raw = np.asarray(t.data, dtype=np.uint8).reshape(-1, 22)
        if raw.shape[0] != nblocks:
            exceptions.append({"tensor": t.name, "error": f"block count {raw.shape[0]} != {nblocks}"})
            continue
        q5_float = gguf.quants.dequantize(raw, GGMLQuantizationType.Q5_0)
        q8_raw = convert_blocks(raw)
        q8_float = gguf.quants.dequantize(q8_raw, GGMLQuantizationType.Q8_0)
        if q5_float.shape != q8_float.shape:
            exceptions.append({"tensor": t.name, "error": f"shape {q5_float.shape} != {q8_float.shape}"})
            continue
        a = q5_float.reshape(-1).view(np.uint32)
        b = q8_float.reshape(-1).view(np.uint32)
        diff = int(np.count_nonzero(a != b))
        scale_same = bool(np.array_equal(raw[:, :2], q8_raw[:, :2]))
        entry = {
            "name": t.name,
            "shape": [int(x) for x in t.shape],
            "n_elements": elems,
            "n_blocks": nblocks,
            "scale_bytes_identical": scale_same,
            "bit_mismatches": diff,
            "all_bits_identical": diff == 0,
        }
        report["tensors"].append(entry)
        total_elements += elems
        total_bits += diff
        if diff or not scale_same:
            exceptions.append({"tensor": t.name, "bit_mismatches": diff, "scale_same": scale_same})
    report["total_elements"] = total_elements
    report["total_bit_mismatches"] = total_bits
    report["exceptions"] = exceptions
    report["all_bit_identical"] = bool(q5_tensors and not exceptions and total_bits == 0)
    Path(args.out_json).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({
        "q5_0_tensors": report["q5_0_tensors"],
        "total_elements": total_elements,
        "total_bit_mismatches": total_bits,
        "exceptions": len(exceptions),
        "all_bit_identical": report["all_bit_identical"],
        "out": args.out_json,
    }))
    return 0 if report["all_bit_identical"] else 1


if __name__ == "__main__":
    sys.exit(main())
