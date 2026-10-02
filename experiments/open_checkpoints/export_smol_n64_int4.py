#!/usr/bin/env python3
"""Stream a pinned SmolLM2 safetensors checkpoint into a rowwise INT4 pack.

The output is a staging format for N64 streaming work, not yet the current
Tensor64 runtime ABI. Rank-2 matrices use symmetric rowwise INT4 and FP32
row scales; rank-1 normalization vectors are stored as big-endian FP32.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import mmap
import re
import struct
from pathlib import Path

import numpy as np


MAGIC = b"T64SMLI4"
VERSION = 1
HEADER = struct.Struct(">8sIIQ10I")
RECORD = struct.Struct(">64sII4I4I32s24s")
HEADER_BYTES = HEADER.size
RECORD_BYTES = RECORD.size
ALIGNMENT = 16
DTYPE_INT4_ROW_FP32_SCALE = 1
DTYPE_FP32 = 2
EXPECTED_REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
EXPECTED_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"


def align_up(value: int) -> int:
    return (value + ALIGNMENT - 1) & ~(ALIGNMENT - 1)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sort_key(name: str) -> tuple[int, int, str]:
    if name == "model.embed_tokens.weight":
        return (0, 0, name)
    match = re.match(r"model\.layers\.(\d+)\.", name)
    if match:
        return (1, int(match.group(1)), name)
    if name == "model.norm.weight":
        return (2, 0, name)
    return (3, 0, name)


def decode_bf16(source: mmap.mmap, byte_offset: int, count: int) -> np.ndarray:
    bits = np.frombuffer(source, dtype="<u2", count=count, offset=byte_offset)
    return (bits.astype(np.uint32) << 16).view(np.float32)


def load_safetensors_index(source: mmap.mmap) -> tuple[dict, int]:
    header_len = struct.unpack_from("<Q", source, 0)[0]
    header_end = 8 + header_len
    header = json.loads(source[8:header_end].decode("utf-8"))
    tensors = {name: value for name, value in header.items() if name != "__metadata__"}
    if not tensors:
        raise ValueError("checkpoint contains no tensors")
    return tensors, header_end


def tensor_shape(value: dict) -> tuple[int, ...]:
    if value.get("dtype") != "BF16":
        raise ValueError(f"expected BF16, found {value.get('dtype')}")
    shape = tuple(int(dimension) for dimension in value["shape"])
    if len(shape) not in (1, 2) or any(dimension <= 0 for dimension in shape):
        raise ValueError(f"unsupported tensor shape {shape}")
    return shape


def layout_for(tensors: dict) -> tuple[list[dict], int]:
    ordered = sorted(tensors.items(), key=lambda item: sort_key(item[0]))
    data_cursor = align_up(HEADER_BYTES + RECORD_BYTES * len(ordered))
    records = []
    for name, info in ordered:
        shape = tensor_shape(info)
        name_bytes = name.encode("ascii")
        if len(name_bytes) >= 64:
            raise ValueError(f"tensor name does not fit pack record: {name}")
        if len(shape) == 2:
            rows, columns = shape
            if columns % 2:
                raise ValueError(f"INT4 rows need even width: {name} {shape}")
            data_bytes = rows * (columns // 2)
            scale_bytes = rows * 4
            dtype = DTYPE_INT4_ROW_FP32_SCALE
        else:
            data_bytes = int(np.prod(shape)) * 4
            scale_bytes = 0
            dtype = DTYPE_FP32
        data_offset = align_up(data_cursor)
        scale_offset = align_up(data_offset + data_bytes) if scale_bytes else 0
        record_end = align_up(scale_offset + scale_bytes if scale_bytes else data_offset + data_bytes)
        records.append(
            {
                "name": name,
                "name_bytes": name_bytes,
                "shape": shape,
                "source_offsets": tuple(int(x) for x in info["data_offsets"]),
                "dtype": dtype,
                "data_offset": data_offset,
                "data_bytes": data_bytes,
                "scale_offset": scale_offset,
                "scale_bytes": scale_bytes,
                "record_end": record_end,
            }
        )
        data_cursor = record_end
    if data_cursor >= 2**32:
        raise ValueError("pack v1 currently uses 32-bit payload offsets")
    return records, data_cursor


def quantized_matrix_blocks(
    source: mmap.mmap,
    source_base: int,
    tensor: dict,
    shape: tuple[int, int],
    destination,
    scale_destination,
    block_rows: int,
    aggregate: dict,
) -> str:
    rows, columns = shape
    start, end = tensor["source_offsets"]
    expected_bytes = rows * columns * 2
    if end - start != expected_bytes:
        raise ValueError(f"BF16 byte length differs from shape for {tensor['name']}")
    digest = hashlib.sha256()
    for first_row in range(0, rows, block_rows):
        count_rows = min(block_rows, rows - first_row)
        count = count_rows * columns
        source_offset = source_base + start + first_row * columns * 2
        values = decode_bf16(source, source_offset, count).reshape(count_rows, columns)
        if not np.isfinite(values).all():
            raise ValueError(f"non-finite weight in {tensor['name']}")
        maxima = np.max(np.abs(values), axis=1)
        scales = np.where(maxima > 0.0, maxima / np.float32(7.0), 1.0).astype(np.float32)
        codes = np.clip(np.rint(values / scales[:, None]), -7, 7).astype(np.int8)
        unsigned = codes.view(np.uint8)
        packed = (unsigned[:, 0::2] & 0x0F) | ((unsigned[:, 1::2] & 0x0F) << 4)
        packed_bytes = packed.tobytes(order="C")
        scale_bytes = scales.astype(">f4").tobytes(order="C")
        destination.write(packed_bytes)
        scale_destination.write(scale_bytes)
        digest.update(packed_bytes)
        digest.update(scale_bytes)

        error = codes.astype(np.float32) * scales[:, None] - values
        aggregate["elements"] += int(values.size)
        aggregate["rows"] += int(count_rows)
        aggregate["squared_error"] += float(np.sum(error * error, dtype=np.float64))
        aggregate["source_squared_norm"] += float(np.sum(values * values, dtype=np.float64))
        aggregate["max_abs_error"] = max(aggregate["max_abs_error"], float(np.max(np.abs(error))))
        aggregate["zero_rows"] += int(np.count_nonzero(maxima == 0.0))
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--model-id", default=EXPECTED_MODEL)
    parser.add_argument("--revision", default=EXPECTED_REVISION)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--block-rows", type=int, default=128)
    args = parser.parse_args()

    if args.model_id != EXPECTED_MODEL or args.revision != EXPECTED_REVISION:
        raise ValueError("this exporter is pinned to the reviewed SmolLM2 Instruct revision")
    if args.block_rows < 1:
        raise ValueError("block rows must be positive")
    model_dir = args.model_dir.expanduser().resolve()
    source_path = model_dir / "model.safetensors"
    config_path = model_dir / "config.json"
    output = args.output.expanduser().resolve()
    manifest_path = args.manifest.expanduser().resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if (
        config.get("model_type") != "llama"
        or config.get("hidden_size") != 576
        or config.get("num_hidden_layers") != 30
        or config.get("intermediate_size") != 1536
        or config.get("num_attention_heads") != 9
        or config.get("num_key_value_heads") != 3
        or config.get("vocab_size") != 49152
        or config.get("tie_word_embeddings") is not True
    ):
        raise ValueError("local config differs from the expected SmolLM2-135M-Instruct shape")

    source_sha = sha256_file(source_path)
    if source_sha != "5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c":
        raise ValueError("local checkpoint weight hash differs from the pinned revision")

    expected_shapes = {
        "model.embed_tokens.weight": (49152, 576),
        "model.norm.weight": (576,),
    }
    matrix_name_tail_shapes = {
        "self_attn.q_proj.weight": (576, 576),
        "self_attn.k_proj.weight": (192, 576),
        "self_attn.v_proj.weight": (192, 576),
        "self_attn.o_proj.weight": (576, 576),
        "mlp.gate_proj.weight": (1536, 576),
        "mlp.up_proj.weight": (1536, 576),
        "mlp.down_proj.weight": (576, 1536),
        "input_layernorm.weight": (576,),
        "post_attention_layernorm.weight": (576,),
    }

    with source_path.open("rb") as source_file:
        with mmap.mmap(source_file.fileno(), 0, access=mmap.ACCESS_READ) as source:
            tensors, source_base = load_safetensors_index(source)
            if "lm_head.weight" in tensors:
                raise ValueError("checkpoint unexpectedly stores a separate tied LM head")
            if len(tensors) != 272:
                raise ValueError(f"expected 272 tensors, found {len(tensors)}")
            for name, info in tensors.items():
                shape = tensor_shape(info)
                expected = expected_shapes.get(name)
                if name.startswith("model.layers."):
                    match = re.fullmatch(r"model\.layers\.(\d+)\.(.*)", name)
                    if not match:
                        raise ValueError(f"unexpected layer tensor name: {name}")
                    layer = int(match.group(1))
                    if not 0 <= layer < 30:
                        raise ValueError(f"out-of-range layer index: {name}")
                    expected = matrix_name_tail_shapes.get(match.group(2))
                if expected != shape:
                    raise ValueError(f"unexpected shape for {name}: {shape}, wanted {expected}")

            records, total_bytes = layout_for(tensors)
            if output.exists():
                raise FileExistsError(f"refusing to overwrite {output}")
            output.parent.mkdir(parents=True, exist_ok=True)
            aggregate = {
                "elements": 0,
                "rows": 0,
                "squared_error": 0.0,
                "source_squared_norm": 0.0,
                "max_abs_error": 0.0,
                "zero_rows": 0,
            }
            tensor_reports = []

            with output.open("w+b") as destination:
                destination.truncate(total_bytes)
                destination.seek(HEADER_BYTES)
                for record in records:
                    name_buffer = record["name_bytes"].ljust(64, b"\0")
                    shape = record["shape"]
                    dims = list(shape) + [0] * (4 - len(shape))
                    record_bytes = RECORD.pack(
                        name_buffer,
                        record["dtype"],
                        len(shape),
                        *dims,
                        record["data_offset"],
                        record["data_bytes"],
                        record["scale_offset"],
                        record["scale_bytes"],
                        b"\0" * 32,
                        b"\0" * 24,
                    )
                    destination.write(record_bytes)

                for record in records:
                    destination.seek(record["data_offset"])
                    tensor_info = tensors[record["name"]]
                    if len(record["shape"]) == 2:
                        destination.seek(record["data_offset"])
                        # Scales are a separate contiguous stream after the codes.
                        class ScaleWriter:
                            def __init__(self, target, offset):
                                self.target = target
                                self.offset = offset

                            def write(self, data):
                                position = self.target.tell()
                                self.target.seek(self.offset)
                                result = self.target.write(data)
                                self.offset += result
                                self.target.seek(position)
                                return result

                        scale_writer = ScaleWriter(destination, record["scale_offset"])
                        tensor_hash = quantized_matrix_blocks(
                            source,
                            source_base,
                            {"name": record["name"], "source_offsets": record["source_offsets"]},
                            record["shape"],
                            destination,
                            scale_writer,
                            args.block_rows,
                            aggregate,
                        )
                    else:
                        values = decode_bf16(
                            source,
                            source_base + record["source_offsets"][0],
                            int(np.prod(record["shape"])),
                        )
                        if not np.isfinite(values).all():
                            raise ValueError(f"non-finite norm values in {record['name']}")
                        norm_bytes = values.astype(">f4").tobytes(order="C")
                        destination.seek(record["data_offset"])
                        destination.write(norm_bytes)
                        tensor_hash = hashlib.sha256(norm_bytes).hexdigest()
                    tensor_reports.append(
                        {
                            "name": record["name"],
                            "shape": list(record["shape"]),
                            "dtype": "int4_rowwise_fp32_scale"
                            if record["dtype"] == DTYPE_INT4_ROW_FP32_SCALE
                            else "fp32",
                            "data_offset": record["data_offset"],
                            "data_bytes": record["data_bytes"],
                            "scale_offset": record["scale_offset"] or None,
                            "scale_bytes": record["scale_bytes"],
                            "sha256": tensor_hash,
                        }
                    )

                header_bytes = HEADER.pack(
                    MAGIC,
                    VERSION,
                    align_up(HEADER_BYTES + RECORD_BYTES * len(records)),
                    total_bytes,
                    len(records),
                    49152,
                    576,
                    30,
                    1536,
                    9,
                    3,
                    64,
                    8192,
                    0,
                )
                destination.seek(0)
                destination.write(header_bytes)

    total_int4_elements = aggregate["elements"]
    manifest = {
        "format": "T64SMLI4 v1 (staging; not current Tensor64 runtime ABI)",
        "model_id": args.model_id,
        "revision": args.revision,
        "source_checkpoint_sha256": source_sha,
        "config_sha256": sha256_file(config_path),
        "weight_tensor_count": len(records),
        "trainable_parameter_count": 134515008,
        "tied_embeddings": True,
        "quantization": {
            "matrix_weights": "symmetric rowwise INT4, nearest-even, clip [-7, 7]",
            "row_scale": "FP32, max_abs / 7; zero row scale = 1",
            "norm_vectors": "FP32 expanded from BF16 source",
            "nibble_order": "lower column in low nibble, next column in high nibble",
        },
        "dimensions": {
            "vocab": 49152,
            "hidden": 576,
            "layers": 30,
            "ffn": 1536,
            "query_heads": 9,
            "kv_heads": 3,
            "head_dim": 64,
            "official_max_position_embeddings": 8192,
        },
        "source_payload_sha256": sha256_file(source_path),
        "pack_path": str(output),
        "pack_bytes": total_bytes,
        "pack_sha256": sha256_file(output),
        "int4_matrix_elements": total_int4_elements,
        "int4_matrix_rows": aggregate["rows"],
        "zero_rows": aggregate["zero_rows"],
        "quantization_error": {
            "mse": aggregate["squared_error"] / max(1, total_int4_elements),
            "rmse": (aggregate["squared_error"] / max(1, total_int4_elements)) ** 0.5,
            "relative_rmse": (aggregate["squared_error"] / max(1, aggregate["source_squared_norm"])) ** 0.5,
            "max_abs_error": aggregate["max_abs_error"],
        },
        "records": tensor_reports,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "pack": str(output),
                "pack_bytes": total_bytes,
                "pack_mib": round(total_bytes / 2**20, 3),
                "pack_sha256": manifest["pack_sha256"],
                "tensor_count": len(records),
                "int4_matrix_elements": total_int4_elements,
                "quantization_error": manifest["quantization_error"],
                "manifest": str(manifest_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
