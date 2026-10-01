#!/usr/bin/env python3
"""Source-config-derived decode cost estimates for Tensor64 architecture references.

This is architecture bookkeeping, not an N64 performance predictor. It counts
dominant matrix tensors from pinned public configs and applies an explicit,
idealized quantization and state-traffic model.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "docs" / "research" / "model_configs"


@dataclass
class TensorCost:
    name: str
    rows: int
    cols: int
    count: int = 1

    @property
    def params(self) -> int:
        return self.rows * self.cols * self.count


@dataclass
class ModelCost:
    name: str
    source_model: str
    source_revision: str
    architecture: str
    source_vocab: int
    vocab: int
    source_hidden: int
    width_multiplier: float
    depth_multiplier: float
    tie_embeddings: bool
    hidden: int
    layers: int
    attention_layers: int
    conv_layers: int
    recurrent_layers: int
    tensors: list[TensorCost]
    query_heads: int
    kv_heads: int
    head_dim: int
    recurrent_state_elements: int = 0
    conv_history_elements: int = 0

    @property
    def matrix_params(self) -> int:
        return sum(t.params for t in self.tensors)


def matrix_bytes(rows: int, cols: int, count: int, bits: int, group: int, scale_bytes: int) -> int:
    """Row-wise packed weights plus one symmetric scale per row/group."""
    row_weight_bytes = (cols * bits + 7) // 8
    row_scales = math.ceil(cols / group) * scale_bytes
    return rows * count * (row_weight_bytes + row_scales)


def load_manifest() -> dict[str, dict]:
    data = json.loads((CONFIG_DIR / "manifest.json").read_text())
    return {entry["model_id"]: entry for entry in data["models"]}


def make_model(
    model_id: str,
    config_file: str,
    manifest: dict[str, dict],
    vocab_override: int | None,
    width_multiplier: float,
    depth_multiplier: float,
) -> ModelCost:
    config = json.loads((CONFIG_DIR / config_file).read_text())
    source_vocab = int(config["vocab_size"])
    vocab = vocab_override or source_vocab
    source_layers = int(config["num_hidden_layers"])

    def scaled(value: int) -> int:
        return max(1, round(value * width_multiplier))

    hidden = scaled(int(config["hidden_size"]))
    layers = max(1, round(source_layers * depth_multiplier))
    model_type = config["model_type"]
    tie = bool(config.get("tie_word_embeddings", config.get("tie_embedding", False)))
    tensors: list[TensorCost] = []

    def add(name: str, rows: int, cols: int, count: int = 1) -> None:
        if count:
            tensors.append(TensorCost(name, rows, cols, count))

    # A tied table is stored once, but serves as a full-vocabulary output
    # projection on every decode step. Untied checkpoints store both matrices.
    add("embedding/output table", vocab, hidden, 1 if tie else 2)
    attention_layers = conv_layers = recurrent_layers = 0
    recurrent_state_elements = conv_history_elements = 0
    kv_heads = int(config.get("num_key_value_heads", config.get("num_attention_heads", 0)))
    q_heads = int(config.get("num_attention_heads", 0))
    source_hidden = int(config["hidden_size"])
    head_dim = scaled(int(config.get("head_dim", source_hidden // max(q_heads, 1))))

    def add_attention(count: int, prefix: str = "attention") -> None:
        if not count:
            return
        q_dim = q_heads * head_dim
        kv_dim = kv_heads * head_dim
        add(f"{prefix} q/k/v", q_dim + 2 * kv_dim, hidden, count)
        add(f"{prefix} output", hidden, q_dim, count)

    if model_type in {"llama", "qwen3"}:
        attention_layers = layers
        add_attention(layers)
        intermediate = scaled(int(config["intermediate_size"]))
        add("SwiGLU gate/up", 2 * intermediate, hidden, layers)
        add("SwiGLU down", hidden, intermediate, layers)
        architecture = "dense GQA Transformer"
    elif model_type == "lfm2":
        layer_types = config["layer_types"]
        source_attention = sum(layer == "full_attention" for layer in layer_types)
        attention_layers = round(layers * source_attention / source_layers)
        conv_layers = layers - attention_layers
        q_heads = int(config["num_attention_heads"])
        kv_heads = int(config["num_key_value_heads"])
        head_dim = scaled(int(config.get("head_dim", source_hidden // q_heads)))
        q_dim, kv_dim = q_heads * head_dim, kv_heads * head_dim
        add("GQA q/k/v", q_dim + 2 * kv_dim, hidden, attention_layers)
        add("GQA output", hidden, q_dim, attention_layers)
        conv_dim = scaled(int(config.get("conv_dim", source_hidden)))
        kernel = int(config["conv_L_cache"])
        add("gated short-conv input", 3 * conv_dim, hidden, conv_layers)
        add("gated short-conv output", hidden, conv_dim, conv_layers)
        add("depthwise short-conv", conv_dim, kernel, conv_layers)
        intermediate = scaled(int(config.get("block_ff_dim", config["intermediate_size"])))
        if config.get("block_auto_adjust_ff_dim", False):
            intermediate = int(2 * intermediate / 3)
            multiple = int(config.get("block_multiple_of", 1))
            intermediate = multiple * math.ceil(intermediate / multiple)
        intermediate = int(intermediate * float(config.get("block_ffn_dim_multiplier", 1.0)))
        add("SwiGLU gate/up", 2 * intermediate, hidden, layers)
        add("SwiGLU down", hidden, intermediate, layers)
        # The cache keeps kernel_size - 1 previous channel vectors per layer.
        conv_history_elements = conv_layers * max(kernel - 1, 0) * conv_dim
        architecture = "short-convolution + GQA"
    elif model_type == "granitemoehybrid":
        layer_types = config["layer_types"]
        source_attention = sum(layer == "attention" for layer in layer_types)
        attention_layers = round(layers * source_attention / source_layers)
        recurrent_layers = layers - attention_layers
        add_attention(attention_layers)
        intermediate = scaled(int(config.get("shared_intermediate_size", config["intermediate_size"])))
        add("shared gated FFN gate/up", 2 * intermediate, hidden, layers)
        add("shared gated FFN down", hidden, intermediate, layers)
        inner = int(config["mamba_expand"]) * hidden
        state_size = int(config["mamba_d_state"])
        groups = int(config["mamba_n_groups"])
        mamba_heads = int(config["mamba_n_heads"])
        mamba_head_dim = scaled(int(config["mamba_d_head"]))
        conv_dim = inner + 2 * groups * state_size
        projection_size = inner + conv_dim + mamba_heads
        kernel = int(config["mamba_d_conv"])
        add("Mamba input projection", projection_size, hidden, recurrent_layers)
        add("Mamba output projection", hidden, inner, recurrent_layers)
        add("Mamba depthwise conv", conv_dim, kernel, recurrent_layers)
        conv_history_elements = recurrent_layers * max(kernel - 1, 0) * conv_dim
        recurrent_state_elements = recurrent_layers * mamba_heads * mamba_head_dim * state_size
        architecture = "Mamba2 + GQA" if recurrent_layers else "dense GQA Transformer"
    else:
        raise ValueError(f"unsupported config model_type {model_type!r} for {model_id}")

    entry = manifest[model_id]
    return ModelCost(
        name=model_id.rsplit("/", 1)[-1],
        source_model=model_id,
        source_revision=entry["revision"],
        architecture=architecture,
        source_vocab=source_vocab,
        vocab=vocab,
        source_hidden=source_hidden,
        width_multiplier=width_multiplier,
        depth_multiplier=depth_multiplier,
        tie_embeddings=tie,
        hidden=hidden,
        layers=layers,
        attention_layers=attention_layers,
        conv_layers=conv_layers,
        recurrent_layers=recurrent_layers,
        tensors=tensors,
        query_heads=q_heads,
        kv_heads=kv_heads,
        head_dim=head_dim,
        recurrent_state_elements=recurrent_state_elements,
        conv_history_elements=conv_history_elements,
    )


REFERENCES = [
    ("HuggingFaceTB/SmolLM2-135M", "HuggingFaceTB--SmolLM2-135M.json"),
    ("LiquidAI/LFM2.5-230M-Base", "LiquidAI--LFM2.5-230M-Base.json"),
    ("ibm-granite/granite-4.0-h-350m", "ibm-granite--granite-4.0-h-350m.json"),
    ("ibm-granite/granite-4.0-350m", "ibm-granite--granite-4.0-350m.json"),
    ("Qwen/Qwen3-0.6B", "Qwen--Qwen3-0.6B.json"),
]


def estimate(model: ModelCost, args: argparse.Namespace) -> dict:
    total_params = model.matrix_params
    weight_bytes = sum(
        matrix_bytes(t.rows, t.cols, t.count, args.weight_bits, args.group_size, args.scale_bytes)
        for t in model.tensors
    )
    embedding_matrix_bytes = matrix_bytes(
        model.vocab, model.hidden, 1, args.weight_bits, args.group_size, args.scale_bytes
    )
    embedding_row_bytes = matrix_bytes(
        1, model.hidden, 1, args.weight_bits, args.group_size, args.scale_bytes
    )
    # The output table participates in every decode; the input embedding is a
    # row lookup, not a full matrix multiply/read when the tables are untied.
    active_weight_bytes = (
        weight_bytes if model.tie_embeddings
        else weight_bytes - embedding_matrix_bytes + embedding_row_bytes
    )
    linear_macs = total_params if model.tie_embeddings else total_params - model.vocab * model.hidden
    # Query-key and probability-value MACs for one decode query over the cache.
    context_macs = 2 * model.attention_layers * model.query_heads * model.head_dim * args.context
    kv_state_bytes = (
        model.attention_layers * 2 * model.kv_heads * model.head_dim
        * args.context * args.state_bytes
    )
    conv_state_bytes = model.conv_history_elements * args.state_bytes
    recurrent_state_bytes = model.recurrent_state_elements * args.recurrent_state_bytes
    state_update_traffic = 2 * (conv_state_bytes + recurrent_state_bytes)
    stored_params = args.published_totals.get(model.source_model)
    # Qwen3-0.6B declares tied embeddings, but its safetensors snapshot contains
    # both the embedding matrix and an equal-sized lm_head tensor.
    unique_published = stored_params
    if model.source_model == "Qwen/Qwen3-0.6B" and stored_params:
        unique_published -= model.source_vocab * model.source_hidden
    return {
        "model": asdict(model),
        "matrix_params_estimate": total_params,
        "published_stored_tensor_params": stored_params,
        "published_unique_params": unique_published,
        "quantized_weight_bytes": weight_bytes,
        "active_weight_bytes_per_token": active_weight_bytes,
        "linear_macs_per_token": linear_macs,
        "attention_context_macs_per_token": context_macs,
        "kv_state_bytes": kv_state_bytes,
        "kv_read_bytes_per_token": kv_state_bytes,
        "kv_append_bytes_per_token": model.attention_layers * 2 * model.kv_heads * model.head_dim * args.state_bytes,
        "conv_state_bytes": conv_state_bytes,
        "recurrent_state_bytes": recurrent_state_bytes,
        "state_update_traffic_bytes_per_token_estimate": state_update_traffic,
        "memory_bytes_per_token_estimate": active_weight_bytes + kv_state_bytes + model.attention_layers * 2 * model.kv_heads * model.head_dim * args.state_bytes + state_update_traffic,
        "total_state_mib": (kv_state_bytes + conv_state_bytes + recurrent_state_bytes) / (1024**2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", type=int, default=128, help="decode context length (default: 128)")
    parser.add_argument("--vocab-override", type=int, help="replace source vocabulary for a descendant scenario")
    parser.add_argument("--width-multiplier", type=float, default=1.0, help="scale hidden/head/FFN widths from source config")
    parser.add_argument("--depth-multiplier", type=float, default=1.0, help="scale layer count; hybrid layer mix is preserved approximately")
    parser.add_argument("--weight-bits", type=int, choices=(2, 3, 4, 8), default=4)
    parser.add_argument("--group-size", type=int, default=32)
    parser.add_argument("--scale-bytes", type=int, default=2, help="symmetric scale metadata bytes per group")
    parser.add_argument("--state-bytes", type=int, default=2, help="KV/conv state bytes per element (default BF16)")
    parser.add_argument("--recurrent-state-bytes", type=int, default=4, help="Mamba state bytes per element (default FP32)")
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    args = parser.parse_args()
    if args.context < 1 or args.group_size < 1 or args.scale_bytes < 0 or args.width_multiplier <= 0 or args.depth_multiplier <= 0 or (args.vocab_override is not None and args.vocab_override < 1):
        parser.error("context, group size, width multiplier, and depth multiplier must be positive; scale bytes must be nonnegative")

    manifest = load_manifest()
    args.published_totals = {
        model_id: item["safetensors"]["total"]
        for model_id, item in manifest.items() if item.get("safetensors")
    }
    rows = [
        estimate(make_model(model_id, filename, manifest, args.vocab_override, args.width_multiplier, args.depth_multiplier), args)
        for model_id, filename in REFERENCES
    ]
    if args.json:
        print(json.dumps(rows, indent=2))
        return

    vocab_label = str(args.vocab_override) if args.vocab_override else "source"
    print(f"Tensor64 reference cost model | context={args.context} | vocab={vocab_label} | width={args.width_multiplier:g}x, depth={args.depth_multiplier:g}x | INT{args.weight_bits} | group={args.group_size}, scale={args.scale_bytes} B")
    print("Quant bytes/param include packed row weights + FP scale metadata; totals omit biases, norms, alignment, and runtime buffers.")
    print("Reference model            Architecture            Params(M)  Weights(MB)  Modeled traffic(MB/token)  State(MiB)  Linear MAC/token(M)")
    for row in rows:
        model = row["model"]
        params_m = row["matrix_params_estimate"] / 1e6
        weight_mb = row["quantized_weight_bytes"] / 1e6
        traffic_mb = row["memory_bytes_per_token_estimate"] / 1e6
        print(f"{model['name']:<26} {model['architecture'][:22]:<22} {params_m:>9.2f} {weight_mb:>12.2f} {traffic_mb:>26.2f} {row['total_state_mib']:>11.2f} {row['linear_macs_per_token']/1e6:>20.2f}")
        published = row["published_unique_params"]
        if published and not args.vocab_override and args.width_multiplier == 1 and args.depth_multiplier == 1:
            delta_pct = (row["matrix_params_estimate"] / published - 1) * 100
            print(f"  formula vs published total: {delta_pct:+.2f}% (norms/biases and implementation-specific tensors omitted)")
    print("Modeled traffic includes active weights + KV context read/append + full conv/recurrent-state read/write. It omits activations and is not a rigorous bound, measured N64 bandwidth, or tokens/s prediction.")


if __name__ == "__main__":
    main()
