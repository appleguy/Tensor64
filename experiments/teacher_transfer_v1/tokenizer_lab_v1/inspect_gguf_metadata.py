#!/usr/bin/env python3
"""Bounded GGUF header/metadata audit for task-scoped teacher qualification.

Native Windows, stdlib only. Does not map/touch tensor data, require CUDA,
load weights or create inference services. Never dumps vocabulary strings.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import struct
import time

PRIMITIVE_FMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h",
                 4: "<I", 5: "<i", 6: "<f", 7: "<?",
                 10: "<Q", 11: "<q", 12: "<d"}
PRIMITIVE_BYTES = {k: struct.calcsize(v) for k, v in PRIMITIVE_FMT.items()}
MAX_TEXT_BYTES = 1 << 18
MAX_STR_BYTES = 1 << 26
MAX_ITEMS = 1_000_000
WANTED = {
    "general.architecture", "general.name", "general.file_type",
    "general.quantization_version",
    "tokenizer.ggml.model", "tokenizer.ggml.bos_token_id",
    "tokenizer.ggml.eos_token_id", "tokenizer.ggml.unknown_token_id",
    "tokenizer.ggml.padding_token_id", "tokenizer.ggml.add_bos_token",
    "tokenizer.ggml.add_eos_token", "tokenizer.ggml.eot_token_id",
}

def exact(stream, n):
    result = stream.read(n)
    if len(result) != n:
        raise ValueError("Truncated GGUF structure")
    return result

def scalar(stream, fmt):
    return struct.unpack(fmt, exact(stream, struct.calcsize(fmt)))[0]

def string(stream, keep: bool):
    n = scalar(stream, "<Q")
    if n > MAX_STR_BYTES:
        raise ValueError(f"GGUF string too large: {n}")
    if keep:
        return exact(stream, n).decode("utf-8")
    stream.seek(n, 1)
    return {"bytes": n}

def typed_value(stream, kind, keep):
    if kind in PRIMITIVE_FMT:
        fmt = PRIMITIVE_FMT[kind]
        if keep:
            return scalar(stream, fmt)
        stream.seek(PRIMITIVE_BYTES[kind], 1)
        return None
    if kind == 8:
        return string(stream, keep)
    if kind == 9:
        elem = scalar(stream, "<I")
        n = scalar(stream, "<Q")
        if n > MAX_ITEMS:
            raise ValueError(f"GGUF array item count excessive: {n}")
        if elem in PRIMITIVE_BYTES:
            stream.seek(n * PRIMITIVE_BYTES[elem], 1)
        elif elem == 8:
            for _ in range(n):
                string(stream, keep=False)
        else:
            raise ValueError(f"Unsupported GGUF nested array type {elem}")
        return {"type": elem, "count": n}
    raise ValueError(f"Unknown GGUF metadata type {kind}")

def inspect(path):
    started = time.perf_counter()
    with path.open("rb") as stream:
        if exact(stream, 4) != b"GGUF":
            raise ValueError("Input is not a GGUF")
        version = scalar(stream, "<I")
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version {version}")
        n_tensors = scalar(stream, "<Q")
        n_metadata = scalar(stream, "<Q")
        if n_tensors > MAX_ITEMS or n_metadata > 100_000:
            raise ValueError("Unbounded GGUF header")
        selected = {}
        array_counts = {}
        allkeys = []
        for _ in range(n_metadata):
            key = string(stream, keep=True)
            typ = scalar(stream, "<I")
            allkeys.append(key)
            keep = key in WANTED or key.endswith((
                ".context_length", ".embedding_length", ".block_count",
                ".head_count", ".head_count_kv", ".expert_count",
                ".expert_used_count", ".sliding_window", ".rope.freq_base",
                ".rope.dimension_count", ".vocab_size",
            ))
            value = typed_value(stream, typ, keep)
            if keep:
                selected[key] = value
            if isinstance(value, dict) and "count" in value:
                if key.endswith((".tokens", ".merges", ".scores", ".token_type")):
                    array_counts[key] = value
        types = Counter()
        head = []
        for _ in range(n_tensors):
            name = string(stream, keep=True)
            rank = scalar(stream, "<I")
            if rank > 8:
                raise ValueError("Unexpected GGUF tensor rank")
            dims = [scalar(stream, "<Q") for __ in range(rank)]
            dtype = scalar(stream, "<I")
            offset = scalar(stream, "<Q")
            types[str(dtype)] += 1
            if re.search(r"(?:^|\.)(?:output|output_norm|token_embd|lm_head|mtp|draft)(?:\.|$)", name):
                head.append({"name": name, "dimensions": dims,
                             "ggml_dtype": dtype, "offset": offset})
        header_bytes = stream.tell()
    return {
        "schema": "t64-gguf-header-qualification-v1",
        "role": "metadata-only: no tensor values, CUDA, teacher forward pass or EOS behavior verified",
        "file": str(path), "file_size_bytes": path.stat().st_size,
        "magic": "GGUF", "gguf_version": version,
        "tensor_count": n_tensors, "metadata_count": n_metadata,
        "header_bytes": header_bytes,
        "metadata_scalars": selected, "selected_array_counts": array_counts,
        "metadata_key_names": sorted(allkeys),
        "ggml_tensor_type_histogram": dict(sorted(types.items())),
        "named_head_and_embedding_tensors": head[:100],
        "head_names_truncated": len(head) > 100,
        "elapsed_ms": round(1000*(time.perf_counter()-started), 3),
        "full_model_sha_not_recomputed": True,
        "model_loaded": False, "gpu_used": False,
        "rights_reviewed_for_student_training": False,
    }

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gguf", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError("GGUF qualification output must be create-only")
    result = inspect(args.gguf)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, sort_keys=True, indent=2)
        f.write("\n")
    print("GGUF_METADATA_ONLY_OK", json.dumps({
        "architecture": result["metadata_scalars"].get("general.architecture"),
        "tensors": result["tensor_count"],
        "meta": result["metadata_count"], "header_bytes": result["header_bytes"],
        "selected_arrays": result["selected_array_counts"],
        "heads": result["named_head_and_embedding_tensors"][:9],
        "elapsed_ms": result["elapsed_ms"],
        "sha256_receipt": hashlib.sha256(args.output.read_bytes()).hexdigest(),
    }, sort_keys=True))

if __name__ == "__main__":
    main()
