#!/usr/bin/env python3
"""Export Monad matrices as D640/G3 8x64 INT4 tiles with big-endian Q0.15 scales."""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

DEFAULT_CHECKPOINT = Path("/Volumes/NVM/Tensor64-Private/working/monad57m")
PRIVATE_ROOT = Path("/Volumes/NVM/Tensor64-Private/working/monad57m").resolve()
LAYERS, VOCAB, DIM, HEADS, KV_HEADS, FFN, CONTEXT = 64, 8192, 256, 4, 4, 768, 2048
EPS, ROPE_THETA = 1.0e-5, 10000.0
MAGIC = b"T64MON1\0"


def pack_tiles(codes: np.ndarray, scales: np.ndarray) -> tuple[bytes, bytes]:
    rows, cols = codes.shape
    if rows % 8 or cols % 64 or scales.shape != (rows // 8, cols // 64):
        raise ValueError(f"invalid tiled shape: codes={codes.shape}, scales={scales.shape}")
    nib = (codes.astype(np.int16) + 8).astype(np.uint16)
    groups = cols // 64
    lanes = nib.reshape(rows // 8, 8, groups, 16, 4)
    words = np.zeros((groups, rows // 8, 16, 8), dtype=np.uint16)
    for index in range(4):
        words |= lanes[..., index].transpose(2, 0, 3, 1) << (4 * index)
    return words.astype(">u2").tobytes(), scales.T.astype(">u2").tobytes()


def quantized_matrix(tensor: torch.Tensor) -> tuple[int, bytes, bytes]:
    matrix = tensor.detach().cpu().float().contiguous()
    rows, cols = matrix.shape
    if rows % 8 or cols % 64 or not torch.isfinite(matrix).all():
        raise ValueError(f"matrix shape/value not exportable: {tuple(matrix.shape)}")
    tiles = matrix.view(rows // 8, 8, cols // 64, 64).permute(0, 2, 1, 3)
    source_scale = (tiles.abs().amax(dim=(-2, -1)) / 7.0).clamp_min(1.0e-8)
    codes = torch.round(tiles / source_scale[..., None, None]).clamp(-8, 7).to(torch.int8)
    exponent = 0
    while float(source_scale.max()) / (1 << exponent) > 32767.0 / 32768.0:
        exponent += 1
    rounded = torch.round(source_scale * (32768.0 / (1 << exponent)))
    q15 = rounded.clamp(1, 32767).to(torch.uint16).cpu().numpy()
    row_major = codes.permute(0, 2, 1, 3).contiguous().view(rows, cols).cpu().numpy()
    codes_blob, scales_blob = pack_tiles(row_major, q15)
    return exponent, codes_blob, scales_blob


def fp32_be(tensor: torch.Tensor) -> bytes:
    value = tensor.detach().cpu().float().contiguous().numpy()
    if not np.isfinite(value).all():
        raise ValueError("non-finite normalization weight")
    return value.astype(">f4", copy=False).tobytes()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def matrix_records(
    reader, stream, name: str, shape: tuple[int, int], exponent_histogram: dict[int, int]
) -> int:
    tensor = reader.get_tensor(name)
    if tuple(tensor.shape) != shape:
        raise ValueError(f"{name}: shape {tuple(tensor.shape)} != {shape}")
    exponent, codes, scales = quantized_matrix(tensor)
    exponent_histogram[exponent] = exponent_histogram.get(exponent, 0) + 1
    stream.write(struct.pack(">B", exponent))
    stream.write(codes)
    stream.write(scales)
    return 1 + len(codes) + len(scales)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--out", type=Path, default=DEFAULT_CHECKPOINT / "monad57m-int4.bin")
    args = parser.parse_args(argv)
    output = args.out.resolve()
    if not output.is_relative_to(PRIVATE_ROOT):
        raise ValueError(f"INT4 weights must stay below {PRIVATE_ROOT}")
    cfg = json.loads((args.checkpoint / "config.json").read_text(encoding="utf-8"))
    expected = {
        "num_hidden_layers": LAYERS,
        "vocab_size": VOCAB,
        "hidden_size": DIM,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "intermediate_size": FFN,
        "max_position_embeddings": CONTEXT,
        "tie_word_embeddings": True,
        "rms_norm_eps": EPS,
        "rope_theta": ROPE_THETA,
    }
    for key, value in expected.items():
        if cfg.get(key) != value:
            raise ValueError(f"config {key}={cfg.get(key)!r}, expected {value!r}")

    header = bytearray(64)
    header[:8] = MAGIC
    words = [
        1, LAYERS, VOCAB, DIM, HEADS, KV_HEADS, FFN, CONTEXT, DIM // HEADS, 1,
        struct.unpack(">I", struct.pack(">f", EPS))[0],
        struct.unpack(">I", struct.pack(">f", ROPE_THETA))[0],
        1, 1 + 7 * LAYERS,
    ]
    for index, word in enumerate(words):
        struct.pack_into(">I", header, 8 + index * 4, word)

    args.checkpoint.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    temp = output.with_suffix(output.suffix + ".tmp")
    tensor_bytes = 0
    exponent_histogram: dict[int, int] = {}
    with safe_open(str(args.checkpoint / "model.safetensors"), framework="pt", device="cpu") as reader:
        with temp.open("wb") as stream:
            stream.write(header)
            tensor_bytes += matrix_records(
                reader, stream, "model.embed_tokens.weight", (VOCAB, DIM), exponent_histogram
            )
            for layer in range(LAYERS):
                prefix = f"model.layers.{layer}."
                stream.write(fp32_be(reader.get_tensor(prefix + "input_layernorm.weight")))
                for projection in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    tensor_bytes += matrix_records(
                        reader,
                        stream,
                        prefix + "self_attn." + projection + ".weight",
                        (DIM, DIM),
                        exponent_histogram,
                    )
                stream.write(fp32_be(reader.get_tensor(prefix + "post_attention_layernorm.weight")))
                for projection, shape in (
                    ("gate_proj", (FFN, DIM)),
                    ("up_proj", (FFN, DIM)),
                    ("down_proj", (DIM, FFN)),
                ):
                    tensor_bytes += matrix_records(
                        reader,
                        stream,
                        prefix + "mlp." + projection + ".weight",
                        shape,
                        exponent_histogram,
                    )
            stream.write(fp32_be(reader.get_tensor("model.norm.weight")))
            stream.flush()
        temp.replace(output)

    source_files = {
        path.relative_to(args.checkpoint).as_posix(): sha256(path)
        for path in sorted(args.checkpoint.rglob("*"))
        if path.is_file()
        and ".cache" not in path.parts
        and not path.name.startswith("monad57m-int4")
    }
    manifest = {
        "schema": "t64-monad57m-int4-v1",
        "source": "PleIAs/Monad",
        "revision": "d8fce6b01ee5c5575bf00a74f6e6463ab5796112",
        "config": expected,
        "layout": "D640/G3 8-row x 64-column tiles; code [-8,7] stored offset-binary; four low-to-high nibbles per BE16 word; per-matrix unsigned binary exponent followed by unsigned Q0.15 scale per 8x64 tile (BE16), effective scale=q15/32768*2^exponent; FP32 BE norm vectors",
        "tensor_bytes_per_token": tensor_bytes,
        "matrix_scale_exponent_histogram": {
            str(exponent): count for exponent, count in sorted(exponent_histogram.items())
        },
        "pack_bytes": output.stat().st_size,
        "pack_sha256": sha256(output),
        "checkpoint_files": source_files,
    }
    manifest_path = output.with_name("monad57m-int4-manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "output": str(output),
                "bytes": output.stat().st_size,
                "tensor_bytes_per_token": tensor_bytes,
                "sha256": manifest["pack_sha256"],
                "manifest": str(manifest_path),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
