#!/usr/bin/env python3
"""Extract the initialized 16K BF16 output head into a minimal shareable shard.

The source vocab-swap artifact contains only the two selected 16K matrices,
not the full teacher checkpoint. This extraction makes the head readable from
WRX's NVM share while preserving hashes back to the full initializer manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path


SOURCE_INITIALIZER_SHA = "4ff728d9afb7844247b720cbc756981dc25d6fd3cfe0904a8473f09fe80fdee9"
VOCAB = 16_384
HIDDEN = 2_688


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()

    if sha256_file(args.source) != SOURCE_INITIALIZER_SHA:
        raise ValueError("source initializer SHA-256 mismatch")
    source = args.source.read_bytes()
    if len(source) < 8:
        raise ValueError("truncated source safetensors file")
    header_len = struct.unpack_from("<Q", source, 0)[0]
    header_end = 8 + header_len
    header = json.loads(source[8:header_end])
    tensor = header.get("lm_head.weight")
    if not tensor or tensor.get("dtype") != "BF16" or tensor.get("shape") != [VOCAB, HIDDEN]:
        raise ValueError("source lm_head has the wrong dtype or shape")
    start, end = tensor["data_offsets"]
    if end - start != VOCAB * HIDDEN * 2:
        raise ValueError("unexpected source lm_head byte size")
    head = source[header_end + start : header_end + end]
    if len(head) != VOCAB * HIDDEN * 2:
        raise ValueError("truncated source lm_head")
    tensor_sha = sha256(head)

    minimal_header = {
        "__metadata__": {
            "schema": "lightning16k-head-init-extract-v1",
            "source_initializer_sha256": SOURCE_INITIALIZER_SHA,
            "lm_head_weight_bytes_sha256": tensor_sha,
        },
        "lm_head.weight": {
            "dtype": "BF16",
            "shape": [VOCAB, HIDDEN],
            "data_offsets": [0, len(head)],
        },
    }
    header_bytes = json.dumps(minimal_header, separators=(",", ":")).encode("utf-8")
    header_bytes += b" " * ((-len(header_bytes)) % 8)
    artifact = struct.pack("<Q", len(header_bytes)) + header_bytes + head

    if args.output.exists() or args.receipt.exists():
        raise FileExistsError("refusing to overwrite extracted head or receipt")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(artifact)
    receipt = {
        "schema": "lightning16k-head-init-extract-v1",
        "source_initializer_sha256": SOURCE_INITIALIZER_SHA,
        "source_initializer_bytes": len(source),
        "tensor": "lm_head.weight",
        "dtype": "BF16",
        "shape": [VOCAB, HIDDEN],
        "lm_head_weight_bytes_sha256": tensor_sha,
        "extracted_head_file_sha256": sha256_file(args.output),
        "extracted_head_file_bytes": args.output.stat().st_size,
        "raw_text_included": False,
    }
    args.receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(receipt, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
