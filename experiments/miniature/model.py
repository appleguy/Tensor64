"""Matched miniature causal language models for the Tensor64 Phase 0 gate.

These are training/evaluation probes, not N64 inference implementations.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten


@dataclass(frozen=True)
class ModelConfig:
    variant: str
    vocab_size: int = 8192
    dim: int = 128
    layers: int = 6
    query_heads: int = 4
    kv_heads: int = 2
    ffn_dim: int = 256
    conv_kernel: int = 3
    max_context: int = 128

    def layer_types(self) -> tuple[str, ...]:
        if self.variant == "dense_gqa":
            return ("attention",) * self.layers
        if self.variant == "shortconv_periodic_gqa":
            # Four bounded-state mixers and two periodic global mixers.
            # This preserves the LFM2-style conv/attention ratio at miniature scale.
            if self.layers != 6:
                raise ValueError("the checked-in hybrid schedule requires six layers")
            return ("conv", "conv", "attention", "conv", "attention", "conv")
        raise ValueError(f"unknown model variant {self.variant!r}")

    def as_dict(self) -> dict:
        result = asdict(self)
        result["layer_types"] = list(self.layer_types())
        return result


def _init_linear(layer: nn.Linear, std: float) -> nn.Linear:
    layer.weight = mx.random.normal(layer.weight.shape) * std
    return layer


class SwiGLU(nn.Module):
    def __init__(self, cfg: ModelConfig, output_std: float):
        super().__init__()
        self.gate = _init_linear(nn.Linear(cfg.dim, cfg.ffn_dim, bias=False), 0.02)
        self.up = _init_linear(nn.Linear(cfg.dim, cfg.ffn_dim, bias=False), 0.02)
        self.down = _init_linear(nn.Linear(cfg.ffn_dim, cfg.dim, bias=False), output_std)

    def __call__(self, x: mx.array) -> mx.array:
        gate = self.gate(x)
        return self.down(nn.silu(gate) * self.up(x))


def _apply_rope(x: mx.array, positions: mx.array, head_dim: int) -> mx.array:
    inv_freq = mx.exp(
        -math.log(10000.0)
        * mx.arange(0, head_dim, 2, dtype=mx.float32)
        / head_dim
    )
    angles = positions[:, None].astype(mx.float32) * inv_freq[None, :]
    cos = mx.cos(angles)[None, None, :, :]
    sin = mx.sin(angles)[None, None, :, :]
    even = x[..., 0::2]
    odd = x[..., 1::2]
    return mx.stack((even * cos - odd * sin, even * sin + odd * cos), axis=-1).reshape(x.shape)


class GroupedQueryAttention(nn.Module):
    def __init__(self, cfg: ModelConfig, output_std: float):
        super().__init__()
        self.cfg = cfg
        self.head_dim = cfg.dim // cfg.query_heads
        if (
            cfg.dim % cfg.query_heads
            or cfg.query_heads % cfg.kv_heads
            or self.head_dim % 2
        ):
            raise ValueError("dimension and GQA head counts are not divisible")
        self.q_proj = _init_linear(
            nn.Linear(cfg.dim, cfg.query_heads * self.head_dim, bias=False), 0.02
        )
        self.k_proj = _init_linear(
            nn.Linear(cfg.dim, cfg.kv_heads * self.head_dim, bias=False), 0.02
        )
        self.v_proj = _init_linear(
            nn.Linear(cfg.dim, cfg.kv_heads * self.head_dim, bias=False), 0.02
        )
        self.out_proj = _init_linear(nn.Linear(cfg.dim, cfg.dim, bias=False), output_std)

    def __call__(self, x: mx.array) -> mx.array:
        batch, length, _ = x.shape
        q = self.q_proj(x).reshape(batch, length, self.cfg.query_heads, self.head_dim)
        k = self.k_proj(x).reshape(batch, length, self.cfg.kv_heads, self.head_dim)
        v = self.v_proj(x).reshape(batch, length, self.cfg.kv_heads, self.head_dim)
        q = q.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)
        positions = mx.arange(length)
        q = _apply_rope(q, positions, self.head_dim)
        k = _apply_rope(k, positions, self.head_dim)
        repeats = self.cfg.query_heads // self.cfg.kv_heads
        k = mx.repeat(k, repeats, axis=1)
        v = mx.repeat(v, repeats, axis=1)
        scores = mx.matmul(q, k.swapaxes(-1, -2)) / math.sqrt(self.head_dim)
        causal = mx.triu(mx.full((length, length), -1.0e9, dtype=mx.float32), k=1)
        probs = mx.softmax(scores + causal[None, None, :, :], axis=-1)
        mixed = mx.matmul(probs, v).transpose(0, 2, 1, 3).reshape(batch, length, self.cfg.dim)
        return self.out_proj(mixed)


class GatedShortConv(nn.Module):
    """LFM2-style gated depthwise causal convolution over channel state."""

    def __init__(self, cfg: ModelConfig, output_std: float):
        super().__init__()
        self.cfg = cfg
        self.in_proj = _init_linear(nn.Linear(cfg.dim, 3 * cfg.dim, bias=False), 0.02)
        self.out_proj = _init_linear(nn.Linear(cfg.dim, cfg.dim, bias=False), output_std)
        self.kernel = mx.random.normal((cfg.dim, cfg.conv_kernel)) * 0.02

    def __call__(self, x: mx.array) -> mx.array:
        batch, length, _ = x.shape
        b, c, raw = mx.split(self.in_proj(x), 3, axis=-1)
        gated = b * raw
        padded = mx.pad(gated, ((0, 0), (self.cfg.conv_kernel - 1, 0), (0, 0)))
        mixed = mx.zeros_like(gated)
        for tap in range(self.cfg.conv_kernel):
            window = padded[:, tap : tap + length, :]
            mixed = mixed + window * self.kernel[:, tap][None, None, :]
        return self.out_proj(c * mixed)


class DecoderLayer(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_type: str):
        super().__init__()
        output_std = 0.02 / math.sqrt(2 * cfg.layers)
        self.operator_norm = nn.RMSNorm(cfg.dim, eps=1e-5)
        if layer_type == "attention":
            self.mixer = GroupedQueryAttention(cfg, output_std)
        elif layer_type == "conv":
            self.mixer = GatedShortConv(cfg, output_std)
        else:
            raise ValueError(f"unsupported layer type {layer_type!r}")
        self.ffn_norm = nn.RMSNorm(cfg.dim, eps=1e-5)
        self.feed_forward = SwiGLU(cfg, output_std)

    def __call__(self, x: mx.array) -> mx.array:
        x = x + self.mixer(self.operator_norm(x))
        return x + self.feed_forward(self.ffn_norm(x))


class MiniatureLM(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.embedding.weight = mx.random.normal(self.embedding.weight.shape) * 0.02
        self.layers = [DecoderLayer(cfg, layer_type) for layer_type in cfg.layer_types()]
        self.final_norm = nn.RMSNorm(cfg.dim, eps=1e-5)

    def __call__(self, token_ids: mx.array) -> mx.array:
        x = self.embedding(token_ids)
        for layer in self.layers:
            x = layer(x)
        return self.embedding.as_linear(self.final_norm(x))


def parameter_count(model: MiniatureLM) -> int:
    return sum(int(parameter.size) for _, parameter in tree_flatten(model.parameters()))


def state_bytes(cfg: ModelConfig, context: int, bytes_per_element: int = 2) -> dict[str, int]:
    attention_layers = cfg.layer_types().count("attention")
    conv_layers = cfg.layer_types().count("conv")
    kv = attention_layers * 2 * cfg.kv_heads * (cfg.dim // cfg.query_heads) * context
    conv = conv_layers * (cfg.conv_kernel - 1) * cfg.dim
    return {
        "attention_state_bytes": kv * bytes_per_element,
        "conv_state_bytes": conv * bytes_per_element,
        "total_state_bytes": (kv + conv) * bytes_per_element,
    }


def model_config(variant: str, vocab_size: int, max_context: int = 128) -> ModelConfig:
    return ModelConfig(variant=variant, vocab_size=vocab_size, max_context=max_context)
