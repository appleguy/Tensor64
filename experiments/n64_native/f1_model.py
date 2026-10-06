"""Topology-faithful FP32 reference for Tensor64 F1.

F1 preserves Falcon-H1's width-512 parallel attention + Mamba structure while
reducing depth, Mamba inner/state sizes, FFN width, and replacing the tied
vocabulary head with an independent rank-128 head. This module represents the
candidate topology and parameter ledger only. It is not target-numeric or
candidate-quality evidence.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten


@dataclass(frozen=True)
class F1Config:
    vocab_size: int = 32768
    dim: int = 512
    layers: int = 12
    ffn_dim: int = 512
    mamba_inner: int = 512
    mamba_state: int = 32
    mamba_heads: int = 16
    mamba_head_dim: int = 32
    query_heads: int = 8
    kv_heads: int = 2
    attention_head_dim: int = 64
    conv_kernel: int = 4
    head_rank: int = 128
    max_context: int = 512

    def validate(self) -> None:
        if self.layers != 12:
            raise ValueError("F1 v1 requires exactly 12 logical layers")
        if self.mamba_heads * self.mamba_head_dim != self.mamba_inner:
            raise ValueError("F1 Mamba heads must cover the inner width")
        if self.query_heads * self.attention_head_dim != self.dim:
            raise ValueError("F1 query heads must cover the residual width")
        if self.query_heads % self.kv_heads:
            raise ValueError("F1 GQA query heads must divide by KV heads")
        if self.kv_heads * self.attention_head_dim != 128:
            raise ValueError("F1 v1 requires 128-wide K/V projections")


def _init_linear(layer: nn.Linear, std: float = 0.02) -> nn.Linear:
    layer.weight = mx.random.normal(layer.weight.shape) * std
    if "bias" in layer:
        layer.bias = mx.zeros_like(layer.bias)
    return layer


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
    return mx.stack(
        (even * cos - odd * sin, even * sin + odd * cos), axis=-1
    ).reshape(x.shape)


class F1Attention(nn.Module):
    def __init__(self, cfg: F1Config):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.q_proj = _init_linear(
            nn.Linear(cfg.dim, cfg.query_heads * cfg.attention_head_dim, bias=False)
        )
        self.k_proj = _init_linear(
            nn.Linear(cfg.dim, cfg.kv_heads * cfg.attention_head_dim, bias=False)
        )
        self.v_proj = _init_linear(
            nn.Linear(cfg.dim, cfg.kv_heads * cfg.attention_head_dim, bias=False)
        )
        self.out_proj = _init_linear(nn.Linear(cfg.dim, cfg.dim, bias=False))

    def __call__(self, x: mx.array) -> mx.array:
        batch, length, _ = x.shape
        cfg = self.cfg
        q = self.q_proj(x).reshape(
            batch, length, cfg.query_heads, cfg.attention_head_dim
        ).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(
            batch, length, cfg.kv_heads, cfg.attention_head_dim
        ).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(
            batch, length, cfg.kv_heads, cfg.attention_head_dim
        ).transpose(0, 2, 1, 3)
        positions = mx.arange(length)
        q = _apply_rope(q, positions, cfg.attention_head_dim)
        k = _apply_rope(k, positions, cfg.attention_head_dim)
        repeats = cfg.query_heads // cfg.kv_heads
        k = mx.repeat(k, repeats, axis=1)
        v = mx.repeat(v, repeats, axis=1)
        scores = mx.matmul(q, k.swapaxes(-1, -2)) / math.sqrt(
            cfg.attention_head_dim
        )
        causal = mx.triu(
            mx.full((length, length), -1.0e9, dtype=mx.float32), k=1
        )
        probs = mx.softmax(scores + causal[None, None, :, :], axis=-1)
        mixed = mx.matmul(probs, v).transpose(0, 2, 1, 3)
        return self.out_proj(mixed.reshape(batch, length, cfg.dim))


class F1MambaMixer(nn.Module):
    """Float structural reference for the reduced Falcon-style Mamba branch."""

    def __init__(self, cfg: F1Config):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        projection_rows = (
            2 * cfg.mamba_inner
            + 2 * cfg.mamba_state
            + cfg.mamba_heads
        )
        if projection_rows != 1104:
            raise ValueError("F1 v1 Mamba input projection must have 1104 rows")
        self.in_proj = _init_linear(nn.Linear(cfg.dim, projection_rows, bias=False))

        conv_channels = cfg.mamba_inner + 2 * cfg.mamba_state
        if conv_channels != 576:
            raise ValueError("F1 v1 depthwise conv must have 576 channels")
        self.conv_kernel = (
            mx.random.normal((conv_channels, cfg.conv_kernel)) * 0.02
        )
        self.conv_bias = mx.zeros((conv_channels,))
        self.a_log = mx.zeros((cfg.mamba_heads,))
        self.d = mx.ones((cfg.mamba_heads,))
        self.dt_bias = mx.zeros((cfg.mamba_heads,))
        self.out_proj = _init_linear(
            nn.Linear(cfg.mamba_inner, cfg.dim, bias=False)
        )

    def __call__(self, x: mx.array) -> mx.array:
        batch, length, _ = x.shape
        cfg = self.cfg
        projected = self.in_proj(x)
        z, x_stream, b_stream, c_stream, dt = mx.split(
            projected,
            [
                cfg.mamba_inner,
                2 * cfg.mamba_inner,
                2 * cfg.mamba_inner + cfg.mamba_state,
                2 * cfg.mamba_inner + 2 * cfg.mamba_state,
            ],
            axis=-1,
        )

        conv_input = mx.concatenate((x_stream, b_stream, c_stream), axis=-1)
        padded = mx.pad(
            conv_input,
            ((0, 0), (cfg.conv_kernel - 1, 0), (0, 0)),
        )
        convolved = mx.zeros_like(conv_input)
        for tap in range(cfg.conv_kernel):
            convolved = (
                convolved
                + padded[:, tap : tap + length, :]
                * self.conv_kernel[:, tap][None, None, :]
            )
        convolved = convolved + self.conv_bias[None, None, :]
        convolved = nn.silu(convolved)
        x_stream, b_stream, c_stream = mx.split(
            convolved,
            [cfg.mamba_inner, cfg.mamba_inner + cfg.mamba_state],
            axis=-1,
        )

        x_heads = x_stream.reshape(
            batch, length, cfg.mamba_heads, cfg.mamba_head_dim
        )
        z_heads = z.reshape(
            batch, length, cfg.mamba_heads, cfg.mamba_head_dim
        )
        state = mx.zeros(
            (
                batch,
                cfg.mamba_heads,
                cfg.mamba_head_dim,
                cfg.mamba_state,
            ),
            dtype=x.dtype,
        )
        outputs = []
        decay_rate = -mx.exp(self.a_log)
        for position in range(length):
            dt_value = mx.log1p(
                mx.exp(dt[:, position, :] + self.dt_bias[None, :])
            )
            decay = mx.exp(
                dt_value * decay_rate[None, :]
            )
            x_pos = x_heads[:, position, :, :]
            b_pos = b_stream[:, position, :]
            write = (
                dt_value[:, :, None, None]
                * x_pos[:, :, :, None]
                * b_pos[:, None, None, :]
            )
            state = state * decay[:, :, None, None] + write
            c_pos = c_stream[:, position, :]
            read = mx.sum(
                state * c_pos[:, None, None, :],
                axis=-1,
            )
            read = read + self.d[None, :, None] * x_pos
            gate = nn.silu(z_heads[:, position, :, :])
            outputs.append(read * gate)

        mixed = mx.stack(outputs, axis=1).reshape(
            batch, length, cfg.mamba_inner
        )
        return self.out_proj(mixed)


class F1SwiGLU(nn.Module):
    def __init__(self, cfg: F1Config):
        super().__init__()
        self.gate = _init_linear(nn.Linear(cfg.dim, cfg.ffn_dim, bias=False))
        self.up = _init_linear(nn.Linear(cfg.dim, cfg.ffn_dim, bias=False))
        self.down = _init_linear(nn.Linear(cfg.ffn_dim, cfg.dim, bias=False))

    def __call__(self, x: mx.array) -> mx.array:
        return self.down(nn.silu(self.gate(x)) * self.up(x))


class F1Block(nn.Module):
    def __init__(self, cfg: F1Config):
        super().__init__()
        self.operator_norm = nn.RMSNorm(cfg.dim, eps=1e-5)
        self.attention = F1Attention(cfg)
        self.mamba = F1MambaMixer(cfg)
        self.ffn_norm = nn.RMSNorm(cfg.dim, eps=1e-5)
        self.feed_forward = F1SwiGLU(cfg)

    def __call__(self, x: mx.array) -> mx.array:
        operator_input = self.operator_norm(x)
        x = x + self.attention(operator_input) + self.mamba(operator_input)
        return x + self.feed_forward(self.ffn_norm(x))


class F1LM(nn.Module):
    def __init__(self, cfg: F1Config = F1Config()):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.embedding.weight = (
            mx.random.normal(self.embedding.weight.shape) * 0.02
        )
        self.layers = [F1Block(cfg) for _ in range(cfg.layers)]
        self.final_norm = nn.RMSNorm(cfg.dim, eps=1e-5)
        self.head_u = _init_linear(
            nn.Linear(cfg.dim, cfg.head_rank, bias=False)
        )
        self.head_v = _init_linear(
            nn.Linear(cfg.head_rank, cfg.vocab_size, bias=False)
        )

    def __call__(self, token_ids: mx.array) -> mx.array:
        x = self.embedding(token_ids)
        for layer in self.layers:
            x = layer(x)
        x = self.final_norm(x)
        return self.head_v(self.head_u(x))


def parameter_count(model: F1LM) -> int:
    return sum(
        int(parameter.size)
        for _, parameter in tree_flatten(model.parameters())
    )
