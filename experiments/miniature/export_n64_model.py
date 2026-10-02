#!/usr/bin/env python3
"""Export a frozen miniature checkpoint to an aligned, self-describing N64 pack.

Rank-2 tensors use symmetric per-output-row INT8 with FP32 row scales. Rank-1
norm vectors remain FP32. Metadata and FP32 payloads are big-endian; INT8 codes
are stored as raw signed bytes. This v2 format is an integration artifact, not
a final cartridge or inference-runtime ABI.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import struct

import mlx.core as mx
import numpy as np
from mlx.utils import tree_flatten

from model import MiniatureLM, model_config


MAGIC = b"T64MNP2\0"
VERSION = 2
BITS = 8
QMAX = 127
DEFAULT_TRAINING_TOKENS = 10_000_384
DTYPE_INT8_ROW_SCALED = 1
DTYPE_FP32 = 3
VARIANT_IDS = {"dense_gqa": 0, "shortconv_periodic_gqa": 1}
EXPECTED_ACCOUNTING = {
    "dense_gqa": (56, 1_933_312, 14_336, 1_664),
    "shortconv_periodic_gqa": (52, 2_000_384, 15_360, 1_664),
}
HEADER = struct.Struct(">8sIIQ" + "I" * 10 + "32s" * 3)
TENSOR_RECORD = struct.Struct(">HBB4IQQQQQI")
ALIGNMENT = 16


def align_up(value: int, alignment: int = ALIGNMENT) -> int:
    return (value + alignment - 1) & ~(alignment - 1)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def quantize_rows(weight: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, int | float]]:
    rows = np.asarray(weight, dtype=np.float32).reshape(weight.shape[0], -1)
    if rows.size == 0 or not np.isfinite(rows).all():
        raise ValueError("quantized tensor must be nonempty and finite")
    maxima = np.max(np.abs(rows), axis=1)
    scales = np.where(maxima > 0.0, maxima / np.float32(QMAX), 1.0).astype(np.float32)
    if not np.isfinite(scales).all() or np.any(scales <= 0.0):
        raise ValueError("row scales must be finite and positive")
    scaled = rows / scales[:, None]
    rounded = np.rint(scaled)
    codes = np.clip(rounded, -QMAX, QMAX).astype(np.int8)
    return codes, scales, {
        "elements": int(rows.size),
        "rows": int(rows.shape[0]),
        "zero_rows": int(np.count_nonzero(maxima == 0.0)),
        "ties_to_even_cases": int(
            np.count_nonzero(np.abs(scaled) - np.floor(np.abs(scaled)) == 0.5)
        ),
        "clipped_before_saturation": int(
            np.count_nonzero((rounded < -QMAX) | (rounded > QMAX))
        ),
        "scale_min": float(scales.min()),
        "scale_max": float(scales.max()),
    }


def serialize_tensor(name: str, values: np.ndarray, record_offset: int) -> tuple[bytes, dict]:
    name_bytes = name.encode("utf-8")
    if not name_bytes or len(name_bytes) > 65535 or b"\0" in name_bytes:
        raise ValueError(f"invalid tensor name for {name!r}")
    if values.ndim not in (1, 2) or any(int(dimension) <= 0 for dimension in values.shape):
        raise ValueError(f"unsupported tensor shape {values.shape}: {name}")

    if values.ndim == 2:
        codes, scales, quant_stats = quantize_rows(values)
        data = codes.tobytes(order="C")
        scale_data = np.asarray(scales, dtype=">f4").tobytes(order="C")
        dtype = DTYPE_INT8_ROW_SCALED
        stats = {
            "dtype": "int8_row_scaled",
            "shape": list(map(int, values.shape)),
            "rows": int(values.shape[0]),
            "columns_per_row": int(values.shape[1]),
            **quant_stats,
        }
    else:
        if not np.isfinite(values).all():
            raise ValueError(f"FP32 tensor must be finite: {name}")
        data = np.asarray(values, dtype=">f4").tobytes(order="C")
        scale_data = b""
        dtype = DTYPE_FP32
        stats = {
            "dtype": "fp32",
            "shape": list(map(int, values.shape)),
            "elements": int(values.size),
        }

    rank = int(values.ndim)
    dims = list(map(int, values.shape)) + [0] * (4 - rank)
    data_offset = align_up(record_offset + TENSOR_RECORD.size + len(name_bytes))
    scale_offset = align_up(data_offset + len(data)) if scale_data else 0
    payload_end = scale_offset + len(scale_data) if scale_data else data_offset + len(data)
    record_end = align_up(payload_end)
    record = bytearray(record_end - record_offset)
    TENSOR_RECORD.pack_into(
        record,
        0,
        len(name_bytes),
        dtype,
        rank,
        *dims,
        data_offset,
        len(data),
        scale_offset,
        len(scale_data),
        record_end,
        0,
    )
    name_offset = TENSOR_RECORD.size
    record[name_offset : name_offset + len(name_bytes)] = name_bytes
    relative_data_offset = data_offset - record_offset
    record[relative_data_offset : relative_data_offset + len(data)] = data
    if scale_data:
        relative_scale_offset = scale_offset - record_offset
        record[relative_scale_offset : relative_scale_offset + len(scale_data)] = scale_data

    stats.update(
        {
            "record_offset": record_offset,
            "data_offset": data_offset,
            "data_bytes": len(data),
            "scale_offset": scale_offset if scale_data else None,
            "scale_bytes": len(scale_data),
            "record_end": record_end,
            "record_bytes": len(record),
        }
    )
    return bytes(record), stats


def validate_pack(
    path: Path,
    expected: list[dict],
    expected_total_bytes: int,
    expected_variant: str,
) -> None:
    blob = path.read_bytes()
    if len(blob) != expected_total_bytes or len(blob) < HEADER.size:
        raise ValueError("serialized pack size differs from its header plan")
    header = HEADER.unpack_from(blob)
    if header[0] != MAGIC or header[1] != VERSION or header[2] != HEADER.size:
        raise ValueError("serialized pack has invalid identity or version")
    if (
        header[3] != len(blob)
        or header[4] != len(expected)
        or header[11] != VARIANT_IDS[expected_variant]
    ):
        raise ValueError("serialized pack total size, tensor count, or variant is incorrect")

    cursor = HEADER.size
    seen: set[str] = set()
    for record in expected:
        values = TENSOR_RECORD.unpack_from(blob, cursor)
        name_len, dtype, rank = values[:3]
        dims = list(values[3:7])
        data_offset, data_bytes, scale_offset, scale_bytes, record_end, reserved = values[7:]
        name_start = cursor + TENSOR_RECORD.size
        name = blob[name_start : name_start + name_len].decode("utf-8")
        if name != record["name"] or name in seen or reserved != 0:
            raise ValueError(f"invalid or duplicate tensor record: {name!r}")
        seen.add(name)
        shape = list(map(int, record["shape"]))
        padded_dims = shape + [0] * (4 - len(shape))
        if dims != padded_dims or rank != len(shape):
            raise ValueError(f"serialized shape differs for {name}")
        if dtype != (DTYPE_INT8_ROW_SCALED if len(shape) == 2 else DTYPE_FP32):
            raise ValueError(f"serialized dtype differs for {name}")
        if data_offset != record["data_offset"] or data_bytes != record["data_bytes"]:
            raise ValueError(f"serialized data range differs for {name}")
        if scale_offset != (record["scale_offset"] or 0) or scale_bytes != record["scale_bytes"]:
            raise ValueError(f"serialized scale range differs for {name}")
        if record_end != record["record_end"] or record_end > len(blob):
            raise ValueError(f"serialized record end is invalid for {name}")
        if record_end <= cursor or cursor % ALIGNMENT:
            raise ValueError(f"record bounds or alignment are invalid for {name}")
        if data_offset % ALIGNMENT or data_offset + data_bytes > record_end:
            raise ValueError(f"data bounds or alignment are invalid for {name}")
        if dtype == DTYPE_INT8_ROW_SCALED:
            if scale_offset % ALIGNMENT or scale_offset + scale_bytes > record_end:
                raise ValueError(f"scale bounds or alignment are invalid for {name}")
            scale_values = np.frombuffer(
                blob, dtype=">f4", count=shape[0], offset=scale_offset
            )
            if not np.isfinite(scale_values).all() or np.any(scale_values <= 0):
                raise ValueError(f"invalid stored row scales for {name}")
        cursor = record_end
    if cursor != len(blob) or len(seen) != len(expected):
        raise ValueError("serialized pack has trailing bytes or missing tensors")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=Path("eval_outputs/miniature/full"))
    parser.add_argument(
        "--data-dir", type=Path, default=Path("~/Library/Caches/Tensor64/miniature/data")
    )
    parser.add_argument("--manifest-file", type=Path)
    parser.add_argument(
        "--variant",
        choices=("dense_gqa", "shortconv_periodic_gqa"),
        default="shortconv_periodic_gqa",
    )
    parser.add_argument("--seed", type=int, default=42, choices=(42, 43, 44))
    parser.add_argument(
        "--training-tokens",
        type=int,
        default=DEFAULT_TRAINING_TOKENS,
        help="token budget used in the source run directory",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.training_tokens < 1:
        raise ValueError("training token budget must be positive")

    run_root = args.run_root.expanduser().resolve()
    data_dir = args.data_dir.expanduser().resolve()
    output = args.output.expanduser().resolve()
    manifest_output = output.with_suffix(output.suffix + ".json")
    if output.exists() or manifest_output.exists():
        raise FileExistsError(f"model pack output already exists: {output}")

    run_dir = (
        run_root
        / args.variant
        / f"seed-{args.seed:04d}"
        / f"tokens-{args.training_tokens}"
    )
    summary_path = run_dir / "summary.json"
    checkpoint = run_dir / "model.safetensors"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    identity = (
        summary["variant"],
        int(summary["seed"]),
        int(summary["training_tokens"]),
    )
    if identity != (args.variant, args.seed, args.training_tokens):
        raise ValueError(f"checkpoint identity or token budget differs: {summary_path}")
    expected_tokens = (
        int(summary["steps"])
        * int(summary["batch_size"])
        * int(summary["context"])
    )
    if expected_tokens != args.training_tokens:
        raise ValueError(
            f"run step/batch/context accounting differs from token budget: {summary_path}"
        )

    checkpoint_hash = file_sha256(checkpoint)
    if checkpoint_hash != summary["checkpoint_sha256"]:
        raise ValueError(f"checkpoint hash differs from its summary: {checkpoint}")
    vocab = int(summary["model"]["vocab_size"])
    context = int(summary["context"])
    if (vocab, int(summary["model"]["dim"]), int(summary["model"]["layers"]), context) != (
        8192,
        128,
        6,
        128,
    ):
        raise ValueError("checkpoint shape does not match the N64 miniature deployment contract")

    if args.manifest_file is None:
        data_manifest = data_dir / f"wikitext103-manifest-{vocab}.json"
    else:
        data_manifest = args.manifest_file.expanduser()
        if not data_manifest.is_absolute():
            data_manifest = data_dir / data_manifest
        data_manifest = data_manifest.resolve()
    manifest_hash = file_sha256(data_manifest)
    manifest = json.loads(data_manifest.read_text(encoding="utf-8"))
    tokenizer_hash = manifest["tokenizer_sha256"]
    if summary["data_manifest_sha256"] != manifest_hash:
        raise ValueError("checkpoint and dataset manifest hashes differ")
    if summary["tokenizer_sha256"] != tokenizer_hash:
        raise ValueError("checkpoint and tokenizer hashes differ")

    mx.random.seed(args.seed)
    model = MiniatureLM(model_config(args.variant, vocab, context))
    model.load_weights(str(checkpoint), strict=True)
    mx.eval(model.parameters())
    parameters = sorted(tree_flatten(model.parameters()), key=lambda item: item[0])

    records: list[bytes] = []
    tensor_records: list[dict] = []
    offset = HEADER.size
    quantized_elements = quantized_rows = quantized_bytes = scale_bytes = 0
    fp32_elements = fp32_bytes = zero_rows = 0
    for name, value in parameters:
        mx.eval(value)
        host = np.asarray(value, dtype=np.float32)
        record_bytes, record_stats = serialize_tensor(name, host, offset)
        records.append(record_bytes)
        tensor_records.append({"name": name, **record_stats})
        offset += len(record_bytes)
        if record_stats["dtype"] == "int8_row_scaled":
            quantized_elements += int(record_stats["elements"])
            quantized_rows += int(record_stats["rows"])
            quantized_bytes += int(record_stats["data_bytes"])
            scale_bytes += int(record_stats["scale_bytes"])
            zero_rows += int(record_stats["zero_rows"])
        else:
            fp32_elements += int(record_stats["elements"])
            fp32_bytes += int(record_stats["data_bytes"])

    expected_counts = (
        len(tensor_records),
        quantized_elements,
        quantized_rows,
        fp32_elements,
    )
    if expected_counts != EXPECTED_ACCOUNTING[args.variant]:
        raise ValueError(f"unexpected {args.variant} tensor accounting: {expected_counts}")
    total_bytes = offset
    header = HEADER.pack(
        MAGIC,
        VERSION,
        HEADER.size,
        total_bytes,
        len(tensor_records),
        BITS,
        QMAX,
        vocab,
        int(summary["model"]["dim"]),
        int(summary["model"]["layers"]),
        context,
        VARIANT_IDS[args.variant],
        1,  # quantizer: symmetric per-output-row max-abs, round-to-nearest-even
        0,
        bytes.fromhex(checkpoint_hash),
        bytes.fromhex(manifest_hash),
        bytes.fromhex(tokenizer_hash),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as destination:
        destination.write(header)
        for record in records:
            destination.write(record)
    validate_pack(output, tensor_records, total_bytes, args.variant)

    pack_hash = file_sha256(output)
    manifest_out = {
        "format": "Tensor64 N64 model pack v2",
        "endianness": "big-endian metadata and FP32 values; raw signed INT8 codes",
        "alignment_bytes": ALIGNMENT,
        "variant": args.variant,
        "seed": args.seed,
        "training_tokens": int(summary["training_tokens"]),
        "format_bits": BITS,
        "qmax": QMAX,
        "quantizer": "symmetric per-output-row max-abs; ties-to-even; rank-1 FP32",
        "context": context,
        "vocab_size": vocab,
        "hidden_width": int(summary["model"]["dim"]),
        "layers": int(summary["model"]["layers"]),
        "layer_types": model_config(args.variant, vocab, context).as_dict()["layer_types"],
        "checkpoint_sha256": checkpoint_hash,
        "data_manifest_sha256": manifest_hash,
        "tokenizer_sha256": tokenizer_hash,
        "pack_sha256": pack_hash,
        "pack_bytes": total_bytes,
        "header_bytes": HEADER.size,
        "tensor_count": len(tensor_records),
        "quantized_weight_elements": quantized_elements,
        "quantized_rows": quantized_rows,
        "int8_code_bytes": quantized_bytes,
        "fp32_row_scale_bytes": scale_bytes,
        "fp32_unquantized_elements": fp32_elements,
        "fp32_unquantized_bytes": fp32_bytes,
        "all_zero_rows_using_scale_one": zero_rows,
        "record_and_alignment_bytes": total_bytes - (
            HEADER.size + quantized_bytes + scale_bytes + fp32_bytes
        ),
        "script_sha256": file_sha256(Path(__file__).resolve()),
        "tensors": tensor_records,
        "scope": "single resident-format storage image; no decoder working set or N64 runtime claim",
    }
    with manifest_output.open("x", encoding="utf-8") as destination:
        destination.write(json.dumps(manifest_out, indent=2) + "\n")
    print(json.dumps({key: value for key, value in manifest_out.items() if key != "tensors"}, indent=2))
    print(f"Wrote {output}", flush=True)
    print(f"Wrote {manifest_output}", flush=True)


if __name__ == "__main__":
    main()
