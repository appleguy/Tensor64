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
VARIANTS = {0: "dense_gqa", 1: "shortconv_periodic_gqa"}
VARIANT_TENSOR_COUNTS = {"dense_gqa": 56, "shortconv_periodic_gqa": 52}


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
    if variant not in VARIANTS:
        raise ValueError(f"unsupported model-pack variant id: {variant}")
    variant_name = VARIANTS[variant]
    if (magic != PACK_MAGIC or version != PACK_VERSION or
            header_bytes != PACK_HEADER.size or total_bytes != len(blob) or
            tensor_count != VARIANT_TENSOR_COUNTS[variant_name] or bits != 8 or qmax != QMAX or
            (vocab, dim, layers, context, quantizer, reserved) !=
            (8192, 128, 6, 128, 1, 0)):
        raise ValueError("pack identity or configuration differs from the supported miniature contract")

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
        "variant": variant_name,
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

    def __init__(self, tensors: dict[str, PackedTensor], variant: str,
                 context: int = 128,
                 scalar_attention_reductions: bool = False,
                 scalar_rms_norm: bool = False):
        self.tensors = tensors
        if variant not in VARIANT_TENSOR_COUNTS:
            raise ValueError(f"unsupported model variant {variant!r}")
        self.variant = variant
        self.context = context
        self.position = 0
        self.query_heads = 4
        self.kv_heads = 2
        self.head_dim = 32
        self.ffn_dim = 256
        self.conv_layers = ({0, 1, 3, 5} if variant == "shortconv_periodic_gqa" else set())
        self.attention_layers = set(range(6)) - self.conv_layers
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
        self.trace_positions: set[int] = set()
        self.numeric_traces: list[dict] = []
        self.trace_token_id = 0
        self.trace_layer = 0
        self.scalar_attention_reductions = scalar_attention_reductions
        self.scalar_rms_norm = scalar_rms_norm

    def trace(self, token_id: int, layer: int, stage: str,
              values: np.ndarray) -> None:
        if self.position not in self.trace_positions:
            return
        contiguous = np.ascontiguousarray(values, dtype=np.float32).reshape(-1)
        self.numeric_traces.append({
            "position": self.position,
            "token_id": int(token_id),
            "layer": layer,
            "stage": stage,
            "bits": contiguous.view(np.uint32).astype(np.uint32).tolist(),
        })

    def trace_linear(self, name: str, vector: np.ndarray,
                     quantized: np.ndarray, scale: np.float32) -> None:
        self.trace(self.trace_token_id, self.trace_layer,
                   f"linear_input.{name}", vector)
        self.trace(self.trace_token_id, self.trace_layer,
                   f"linear_quantized.{name}", quantized.astype(np.float32))
        self.trace(self.trace_token_id, self.trace_layer,
                   f"linear_scale.{name}", np.asarray([scale], dtype=np.float32))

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
        self.trace_linear(name, vector, activation, activation_scale)
        dots = tensor.values.astype(np.int32) @ activation.astype(np.int32)
        # Keep this order identical to the intended CPU/RSP FP32 epilogue.
        weighted = dots.astype(np.float32) * tensor.scales
        return weighted * activation_scale

    def embedding(self, token_id: int) -> np.ndarray:
        table = self.tensor("embedding.weight")
        return table.values[token_id].astype(np.float32) * table.scales[token_id]

    def rms_norm(self, name: str, vector: np.ndarray) -> np.ndarray:
        weight = self.tensor(name).values
        if self.scalar_rms_norm:
            sum_squares = np.float32(0.0)
            for value in vector:
                square = np.float32(value * value)
                sum_squares = np.float32(sum_squares + square)
            mean_square = np.float32(sum_squares / np.float32(vector.size))
        else:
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

    def attention_mixer(self, layer: int, token_id: int,
                        vector: np.ndarray) -> np.ndarray:
        prefix = f"layers.{layer}.mixer"
        q = self.linear(f"{prefix}.q_proj.weight", vector).reshape(4, 32)
        k = self.linear(f"{prefix}.k_proj.weight", vector).reshape(2, 32)
        v = self.linear(f"{prefix}.v_proj.weight", vector).reshape(2, 32)
        q = np.stack([self.rope(head, self.position) for head in q])
        k = np.stack([self.rope(head, self.position) for head in k])
        self.trace(token_id, layer, "attention.q_rotated", q)
        self.trace(token_id, layer, "attention.k_rotated", k)
        self.trace(token_id, layer, "attention.v", v)
        self.kv_keys[layer][:, self.position, :] = k
        self.kv_values[layer][:, self.position, :] = v
        length = self.position + 1
        result = np.empty((4, 32), dtype=np.float32)
        score_scale = np.float32(1.0 / np.sqrt(np.float32(32.0)))
        for query_head in range(4):
            kv_head = query_head // 2
            if self.scalar_attention_reductions:
                scores = np.empty(length, dtype=np.float32)
                for t in range(length):
                    dot = np.float32(0.0)
                    key = self.kv_keys[layer][kv_head, t]
                    for j in range(self.head_dim):
                        product = np.float32(q[query_head, j] * key[j])
                        dot = np.float32(dot + product)
                    scores[t] = np.float32(dot * score_scale)
            else:
                scores = np.sum(
                    q[query_head][None, :] * self.kv_keys[layer][kv_head, :length],
                    axis=1, dtype=np.float32) * score_scale
            self.trace(token_id, layer, f"attention.scores.head{query_head}", scores)
            scores = scores - np.max(scores)
            probabilities = np.exp(scores).astype(np.float32)
            if self.scalar_attention_reductions:
                probability_sum = np.float32(0.0)
                for t in range(length):
                    probability_sum = np.float32(probability_sum + probabilities[t])
                for t in range(length):
                    probabilities[t] = np.float32(probabilities[t] / probability_sum)
            else:
                probabilities /= np.sum(probabilities, dtype=np.float32)
            self.trace(token_id, layer, f"attention.probs.head{query_head}", probabilities)
            if self.scalar_attention_reductions:
                for j in range(self.head_dim):
                    accumulated = np.float32(0.0)
                    for t in range(length):
                        product = np.float32(
                            probabilities[t] * self.kv_values[layer][kv_head, t, j])
                        accumulated = np.float32(accumulated + product)
                    result[query_head, j] = accumulated
            else:
                result[query_head] = np.sum(
                    probabilities[:, None] * self.kv_values[layer][kv_head, :length],
                    axis=0, dtype=np.float32)
        self.trace(token_id, layer, "attention.weighted_values", result)
        return self.linear(f"{prefix}.out_proj.weight", result.reshape(128))

    def step(self, token_id: int) -> np.ndarray:
        if self.position >= self.context:
            raise ValueError("context limit reached; reset and replay the retained window")
        self.trace_token_id = token_id
        self.trace_layer = 0
        x = self.embedding(token_id)
        for layer in range(6):
            self.trace_layer = layer
            operator_input = self.rms_norm(f"layers.{layer}.operator_norm.weight", x)
            self.trace(token_id, layer, "operator_input", operator_input)
            if layer in self.conv_layers:
                mixed = self.conv_mixer(layer, operator_input)
            else:
                mixed = self.attention_mixer(layer, token_id, operator_input)
            self.trace(token_id, layer, "mixer_output", mixed)
            x = x + mixed
            self.trace(token_id, layer, "residual_after_mixer", x)

            ffn_input = self.rms_norm(f"layers.{layer}.ffn_norm.weight", x)
            self.trace(token_id, layer, "ffn_input", ffn_input)
            prefix = f"layers.{layer}.feed_forward"
            gate = self.linear(f"{prefix}.gate.weight", ffn_input)
            self.trace(token_id, layer, "ffn_gate", gate)
            up = self.linear(f"{prefix}.up.weight", ffn_input)
            self.trace(token_id, layer, "ffn_up", up)
            sigmoid = np.float32(1.0) / (np.float32(1.0) + np.exp(-gate).astype(np.float32))
            product = (gate * sigmoid) * up
            self.trace(token_id, layer, "ffn_product", product)
            down = self.linear(f"{prefix}.down.weight", product)
            self.trace(token_id, layer, "ffn_down", down)
            x = x + down
            self.trace(token_id, layer, "layer_output", x)

        self.trace_layer = 6
        final = self.rms_norm("final_norm.weight", x)
        logits = self.linear("embedding.weight", final)
        self.trace(token_id, 6, "final_norm", final)
        self.position += 1
        return logits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--prompt")
    parser.add_argument("--prompt-ids", type=int, nargs="*")
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--full-logit-ordinals", type=int, nargs="*", default=[])
    parser.add_argument("--trace-positions", type=int, nargs="*", default=[])
    parser.add_argument("--scalar-attention-reductions", action="store_true",
                        help="match the C decoder's sequential FP32 attention reductions")
    parser.add_argument("--scalar-rms-norm", action="store_true",
                        help="match the C decoder's sequential FP32 RMSNorm accumulation")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        raise ValueError("max-new-tokens must be positive")
    full_logit_ordinals = sorted(set(args.full_logit_ordinals))
    if any(ordinal < 0 or ordinal >= args.max_new_tokens for ordinal in full_logit_ordinals):
        raise ValueError("full-logit ordinal is outside the generated-token range")

    pack_path = args.pack.expanduser().resolve()
    metadata, tensors = read_pack(pack_path)
    tokenizer = None
    if args.tokenizer:
        tokenizer_path = args.tokenizer.expanduser().resolve()
        tokenizer_hash = hashlib.sha256(tokenizer_path.read_bytes()).hexdigest()
        if tokenizer_hash != metadata["tokenizer_sha256"]:
            raise ValueError("tokenizer SHA-256 differs from the one embedded in the model pack")
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
    else:
        tokenizer_hash = metadata["tokenizer_sha256"]
    if args.prompt_ids is not None:
        prompt_ids = args.prompt_ids
        if tokenizer and args.prompt and tokenizer.encode(
                args.prompt, add_special_tokens=False).ids != prompt_ids:
            raise ValueError("prompt text does not encode to the supplied prompt IDs")
    else:
        if not tokenizer or args.prompt is None:
            raise ValueError("provide --tokenizer with --prompt, or supply --prompt-ids")
        prompt_ids = tokenizer.encode(args.prompt, add_special_tokens=False).ids
    prompt_text = args.prompt or "<fixed prompt token IDs>"
    if not prompt_ids:
        raise ValueError("prompt encodes to no tokens")
    if any(token_id < 0 or token_id >= metadata["vocab_size"] for token_id in prompt_ids):
        raise ValueError("prompt token ID is outside the packed vocabulary")
    if len(prompt_ids) + args.max_new_tokens > metadata["context"]:
        raise ValueError("prompt plus requested output exceeds the 128-token context")

    model = N64Reference(tensors, metadata["variant"], metadata["context"],
                         args.scalar_attention_reductions, args.scalar_rms_norm)
    model.trace_positions = set(args.trace_positions)
    if any(position < 0 or position >= metadata["context"]
           for position in model.trace_positions):
        raise ValueError("numeric trace position is outside the model context")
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
        "attention_reductions": (
            "sequential FP32 accumulation" if args.scalar_attention_reductions
            else "NumPy FP32 reductions"
        ),
        "rms_norm_reduction": (
            "sequential FP32 accumulation" if args.scalar_rms_norm
            else "NumPy FP32 reduction"
        ),
        "decode": "greedy argmax; prompt-prefill then incremental state; no context eviction",
        "pack": metadata,
        "tokenizer_sha256": tokenizer_hash,
        "prompt": prompt_text,
        "prompt_token_ids": prompt_ids,
        "prompt_token_count": len(prompt_ids),
        "generated_token_ids": generated_ids,
        "generated_tokens": len(generated_ids),
        "full_logit_ordinals": full_logit_ordinals,
        "text": tokenizer.decode(full_ids) if tokenizer else None,
        "quantization": model.quant_stats,
        "numeric_traces": model.numeric_traces,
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
