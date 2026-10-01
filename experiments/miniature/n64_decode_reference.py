#!/usr/bin/env python3
"""Greedy host reference for the Tensor64 N64 INT8 pack and first decode path.

This is a transparent NumPy implementation of the N64 reference contract, not
the MLX training model and not a performance predictor. It reads the exact v2
pack, keeps recurrent state incrementally, and applies dynamic symmetric INT8
activation quantization at each packed linear operator.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import struct

import numpy as np
from tokenizers import Tokenizer


PACK_HEADER = struct.Struct(">8sIIQ" + "I" * 10 + "32s" * 3)
TENSOR_HEADER = struct.Struct(">HBB4IQQQQQI")
PACK_MAGIC = b"T64MNP2\0"
PACK_VERSION = 2
PACK_ALIGNMENT = 16
DTYPE_INT8_ROW_SCALED = 1
DTYPE_FP32 = 3
RMS_EPSILON = np.float32(1e-5)
QMAX = 127


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class PackedTensor:
    def __init__(self, name: str, dtype: int, shape: tuple[int, ...],
                 values: np.ndarray, scales: np.ndarray | None):
        self.name = name
        self.dtype = dtype
        self.shape = shape
        self.values = values
        self.scales = scales


def read_pack(path: Path) -> tuple[dict, dict[str, PackedTensor]]:
    blob = path.read_bytes()
    if len(blob) < PACK_HEADER.size:
        raise ValueError("model pack is shorter than its header")
    fields = PACK_HEADER.unpack_from(blob)
    (magic, version, header_bytes, total_bytes, tensor_count, bits, qmax,
     vocab, dim, layers, context, variant, quantizer, reserved,
     checkpoint_hash, manifest_hash, tokenizer_hash) = fields
    if (magic != PACK_MAGIC or version != PACK_VERSION or
            header_bytes != PACK_HEADER.size or total_bytes != len(blob) or
            tensor_count != 52 or bits != 8 or qmax != QMAX or
            (vocab, dim, layers, context, variant, quantizer, reserved) !=
            (8192, 128, 6, 128, 1, 1, 0)):
        raise ValueError("pack identity or configuration differs from the frozen hybrid contract")

    tensors: dict[str, PackedTensor] = {}
    offset = header_bytes
    while offset < len(blob):
        if offset % PACK_ALIGNMENT or len(blob) - offset < TENSOR_HEADER.size:
            raise ValueError(f"misaligned or truncated tensor record at {offset}")
        record = TENSOR_HEADER.unpack_from(blob, offset)
        (name_bytes, dtype, rank, d0, d1, d2, d3, data_offset, data_bytes,
         scale_offset, scale_bytes, record_end, record_reserved) = record
        dims = (d0, d1, d2, d3)
        if (record_reserved or not 1 <= rank <= 2 or not name_bytes or
                name_bytes > 63 or record_end <= offset or
                record_end > len(blob) or record_end % PACK_ALIGNMENT):
            raise ValueError(f"invalid record header at {offset}")
        shape = tuple(dims[:rank])
        if any(value <= 0 for value in shape) or any(dims[rank:]):
            raise ValueError(f"invalid tensor shape at {offset}: {dims}")
        name_start = offset + TENSOR_HEADER.size
        name_end = name_start + name_bytes
        name = blob[name_start:name_end].decode("ascii")
        expected_data = int(np.prod(shape)) * (1 if dtype == DTYPE_INT8_ROW_SCALED else 4)
        if (name in tensors or data_offset != ((name_end + 15) & ~15) or
                data_offset + data_bytes > record_end or data_bytes != expected_data):
            raise ValueError(f"invalid name or data range for {name!r}")
        if any(blob[name_end:data_offset]):
            raise ValueError(f"nonzero name padding for {name}")

        if dtype == DTYPE_INT8_ROW_SCALED:
            expected_scales = shape[0] * 4
            expected_scale_offset = (data_offset + data_bytes + 15) & ~15
            if (scale_offset != expected_scale_offset or scale_bytes != expected_scales or
                    scale_offset + scale_bytes > record_end or
                    any(blob[data_offset + data_bytes:scale_offset])):
                raise ValueError(f"invalid scale range for {name}")
            values = np.frombuffer(blob, dtype=np.int8, count=int(np.prod(shape)),
                                   offset=data_offset).copy().reshape(shape)
            scales = np.frombuffer(blob, dtype=">f4", count=shape[0],
                                   offset=scale_offset).astype(np.float32)
            if np.any(values == -128) or not np.isfinite(scales).all() or np.any(scales <= 0):
                raise ValueError(f"invalid INT8 values or scales for {name}")
            payload_end = scale_offset + scale_bytes
        elif dtype == DTYPE_FP32:
            if scale_offset or scale_bytes:
                raise ValueError(f"FP32 tensor unexpectedly has scales: {name}")
            values = np.frombuffer(blob, dtype=">f4", count=int(np.prod(shape)),
                                   offset=data_offset).astype(np.float32).reshape(shape)
            if not np.isfinite(values).all():
                raise ValueError(f"non-finite FP32 tensor: {name}")
            scales = None
            payload_end = data_offset + data_bytes
        else:
            raise ValueError(f"unsupported dtype {dtype} for {name}")
        expected_end = (payload_end + 15) & ~15
        if record_end != expected_end or any(blob[payload_end:record_end]):
            raise ValueError(f"invalid record padding for {name}")
        tensors[name] = PackedTensor(name, dtype, shape, values, scales)
        offset = record_end

    if len(tensors) != tensor_count or offset != len(blob):
        raise ValueError(f"pack has {len(tensors)} tensors, expected {tensor_count}")
    metadata = {
        "pack_bytes": len(blob),
        "pack_sha256": sha256_bytes(blob),
        "checkpoint_sha256": checkpoint_hash.hex(),
        "manifest_sha256": manifest_hash.hex(),
        "tokenizer_sha256": tokenizer_hash.hex(),
        "vocab_size": vocab,
        "dim": dim,
        "layers": layers,
        "context": context,
        "variant": "shortconv_periodic_gqa" if variant == 1 else "unknown",
    }
    sidecar = path.with_suffix(path.suffix + ".json")
    if sidecar.exists():
        declared = json.loads(sidecar.read_text(encoding="utf-8"))
        if declared.get("pack_sha256") != metadata["pack_sha256"]:
            raise ValueError("pack SHA-256 differs from its sidecar manifest")
        if declared.get("tokenizer_sha256") != metadata["tokenizer_sha256"]:
            raise ValueError("pack and sidecar tokenizer hashes differ")
    return metadata, tensors


class N64Reference:
    """Incremental FP32-state decoder with packed INT8 linear operators."""

    def __init__(self, tensors: dict[str, PackedTensor], context: int = 128):
        self.tensors = tensors
        self.context = context
        self.position = 0
        self.query_heads = 4
        self.kv_heads = 2
        self.head_dim = 32
        self.ffn_dim = 256
        self.conv_layers = {0, 1, 3, 5}
        self.attention_layers = {2, 4}
        self.kv_keys = {
            layer: np.zeros((self.kv_heads, context, self.head_dim), dtype=np.float32)
            for layer in self.attention_layers
        }
        self.kv_values = {
            layer: np.zeros((self.kv_heads, context, self.head_dim), dtype=np.float32)
            for layer in self.attention_layers
        }
        self.conv_history = {
            layer: np.zeros((2, 128), dtype=np.float32) for layer in self.conv_layers
        }
        self.quant_stats = {"vectors": 0, "ties": 0, "clips": 0,
                            "zero_vectors": 0, "scale_min": None, "scale_max": 0.0}

    def tensor(self, name: str) -> PackedTensor:
        try:
            return self.tensors[name]
        except KeyError as error:
            raise ValueError(f"missing packed tensor: {name}") from error

    def quantize_activation(self, values: np.ndarray) -> tuple[np.ndarray, np.float32]:
        values = np.asarray(values, dtype=np.float32)
        maximum = np.max(np.abs(values))
        scale = (np.float32(maximum / np.float32(QMAX))
                 if maximum != 0 else np.float32(1.0))
        scaled = values / scale
        rounded = np.rint(scaled)
        self.quant_stats["ties"] += int(np.count_nonzero(
            np.abs(scaled) - np.floor(np.abs(scaled)) == np.float32(0.5)))
        self.quant_stats["clips"] += int(np.count_nonzero((rounded < -QMAX) | (rounded > QMAX)))
        self.quant_stats["zero_vectors"] += int(maximum == 0)
        self.quant_stats["vectors"] += 1
        self.quant_stats["scale_min"] = (float(scale) if self.quant_stats["scale_min"] is None
                                            else min(self.quant_stats["scale_min"], float(scale)))
        self.quant_stats["scale_max"] = max(self.quant_stats["scale_max"], float(scale))
        return np.clip(rounded, -QMAX, QMAX).astype(np.int8), scale

    def linear(self, name: str, vector: np.ndarray) -> np.ndarray:
        tensor = self.tensor(name)
        if tensor.dtype != DTYPE_INT8_ROW_SCALED or len(tensor.shape) != 2:
            raise ValueError(f"{name} is not a packed INT8 matrix")
        activation, activation_scale = self.quantize_activation(vector)
        dots = tensor.values.astype(np.int32) @ activation.astype(np.int32)
        # Keep this order identical to the intended CPU/RSP FP32 epilogue.
        weighted = dots.astype(np.float32) * tensor.scales
        return weighted * activation_scale

    def embedding(self, token_id: int) -> np.ndarray:
        table = self.tensor("embedding.weight")
        return table.values[token_id].astype(np.float32) * table.scales[token_id]

    def rms_norm(self, name: str, vector: np.ndarray) -> np.ndarray:
        weight = self.tensor(name).values
        mean_square = np.sum(vector * vector, dtype=np.float32) / np.float32(vector.size)
        inv_rms = np.float32(1.0) / np.sqrt(np.float32(mean_square + RMS_EPSILON))
        return (vector * inv_rms) * weight

    @staticmethod
    def rope(vector: np.ndarray, position: int) -> np.ndarray:
        indices = np.arange(0, vector.size, 2, dtype=np.float32)
        exponent = (np.float32(-np.log(np.float32(10000.0))) * indices) / np.float32(vector.size)
        inv_frequency = np.exp(exponent).astype(np.float32)
        angles = np.float32(position) * inv_frequency
        cosine = np.cos(angles).astype(np.float32)
        sine = np.sin(angles).astype(np.float32)
        rotated = np.empty_like(vector)
        even = vector[0::2]
        odd = vector[1::2]
        rotated[0::2] = even * cosine - odd * sine
        rotated[1::2] = even * sine + odd * cosine
        return rotated

    def conv_mixer(self, layer: int, vector: np.ndarray) -> np.ndarray:
        prefix = f"layers.{layer}.mixer"
        projected = self.linear(f"{prefix}.in_proj.weight", vector)
        b, c, raw = np.split(projected, 3)
        gated = b * raw
        kernel = self.tensor(f"{prefix}.kernel")
        kernel_fp32 = kernel.values.astype(np.float32) * kernel.scales[:, None]
        history = self.conv_history[layer]
        mixed = np.zeros(128, dtype=np.float32)
        # This tap order matches the padded, left-causal model implementation.
        mixed = mixed + history[0] * kernel_fp32[:, 0]
        mixed = mixed + history[1] * kernel_fp32[:, 1]
        mixed = mixed + gated * kernel_fp32[:, 2]
        history[0] = history[1]
        history[1] = gated
        return self.linear(f"{prefix}.out_proj.weight", c * mixed)

    def attention_mixer(self, layer: int, vector: np.ndarray) -> np.ndarray:
        prefix = f"layers.{layer}.mixer"
        q = self.linear(f"{prefix}.q_proj.weight", vector).reshape(4, 32)
        k = self.linear(f"{prefix}.k_proj.weight", vector).reshape(2, 32)
        v = self.linear(f"{prefix}.v_proj.weight", vector).reshape(2, 32)
        q = np.stack([self.rope(head, self.position) for head in q])
        k = np.stack([self.rope(head, self.position) for head in k])
        self.kv_keys[layer][:, self.position, :] = k
        self.kv_values[layer][:, self.position, :] = v
        length = self.position + 1
        result = np.empty((4, 32), dtype=np.float32)
        score_scale = np.float32(1.0 / np.sqrt(np.float32(32.0)))
        for query_head in range(4):
            kv_head = query_head // 2
            scores = np.sum(q[query_head][None, :] * self.kv_keys[layer][kv_head, :length],
                            axis=1, dtype=np.float32) * score_scale
            scores = scores - np.max(scores)
            probabilities = np.exp(scores).astype(np.float32)
            probabilities /= np.sum(probabilities, dtype=np.float32)
            result[query_head] = np.sum(
                probabilities[:, None] * self.kv_values[layer][kv_head, :length],
                axis=0, dtype=np.float32)
        return self.linear(f"{prefix}.out_proj.weight", result.reshape(128))

    def step(self, token_id: int) -> np.ndarray:
        if self.position >= self.context:
            raise ValueError("context limit reached; reset and replay the retained window")
        x = self.embedding(token_id)
        for layer in range(6):
            operator_input = self.rms_norm(f"layers.{layer}.operator_norm.weight", x)
            if layer in self.conv_layers:
                mixed = self.conv_mixer(layer, operator_input)
            else:
                mixed = self.attention_mixer(layer, operator_input)
            x = x + mixed

            ffn_input = self.rms_norm(f"layers.{layer}.ffn_norm.weight", x)
            prefix = f"layers.{layer}.feed_forward"
            gate = self.linear(f"{prefix}.gate.weight", ffn_input)
            up = self.linear(f"{prefix}.up.weight", ffn_input)
            sigmoid = np.float32(1.0) / (np.float32(1.0) + np.exp(-gate).astype(np.float32))
            product = (gate * sigmoid) * up
            down = self.linear(f"{prefix}.down.weight", product)
            x = x + down

        final = self.rms_norm("final_norm.weight", x)
        logits = self.linear("embedding.weight", final)
        self.position += 1
        return logits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--full-logit-ordinals", type=int, nargs="*", default=[])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        raise ValueError("max-new-tokens must be positive")
    full_logit_ordinals = sorted(set(args.full_logit_ordinals))
    if any(ordinal < 0 or ordinal >= args.max_new_tokens for ordinal in full_logit_ordinals):
        raise ValueError("full-logit ordinal is outside the generated-token range")

    pack_path = args.pack.expanduser().resolve()
    tokenizer_path = args.tokenizer.expanduser().resolve()
    metadata, tensors = read_pack(pack_path)
    tokenizer_hash = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
    if tokenizer_hash != metadata["tokenizer_sha256"]:
        raise ValueError("tokenizer SHA-256 differs from the one embedded in the model pack")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    prompt_ids = tokenizer.encode(args.prompt, add_special_tokens=False).ids
    if not prompt_ids:
        raise ValueError("prompt encodes to no tokens")
    if len(prompt_ids) + args.max_new_tokens > metadata["context"]:
        raise ValueError("prompt plus requested output exceeds the 128-token context")

    model = N64Reference(tensors, metadata["context"])
    logits = None
    for token_id in prompt_ids:
        logits = model.step(token_id)

    generated_ids = []
    per_token = []
    for ordinal in range(args.max_new_tokens):
        assert logits is not None
        top_ids = np.argsort(-logits, kind="stable")[:2]
        next_token = int(np.argmax(logits))
        per_token.append({
            "position": model.position - 1,
            "predicted_token_id": next_token,
            "top_two_token_ids": [int(value) for value in top_ids],
            "top_two_logits": [float(logits[value]) for value in top_ids],
        })
        if ordinal in full_logit_ordinals:
            per_token[-1]["full_logits"] = [float(value) for value in logits]
        generated_ids.append(next_token)
        if len(generated_ids) < args.max_new_tokens:
            logits = model.step(next_token)

    full_ids = prompt_ids + generated_ids
    record = {
        "reference": "Tensor64 pack-v2 host decoder; dynamic INT8 activations, FP32 recurrent/nonlinear state",
        "decode": "greedy argmax; prompt-prefill then incremental state; no context eviction",
        "pack": metadata,
        "tokenizer_sha256": tokenizer_hash,
        "prompt": args.prompt,
        "prompt_token_ids": prompt_ids,
        "prompt_token_count": len(prompt_ids),
        "generated_token_ids": generated_ids,
        "generated_tokens": len(generated_ids),
        "full_logit_ordinals": full_logit_ordinals,
        "text": tokenizer.decode(full_ids),
        "quantization": model.quant_stats,
        "per_token": per_token,
    }
    encoded = json.dumps(record, ensure_ascii=False, sort_keys=True, indent=2)
    if args.output:
        output = args.output.expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)


if __name__ == "__main__":
    main()
