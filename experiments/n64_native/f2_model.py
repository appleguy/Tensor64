"""Topology-faithful FP32 training reference for Tensor64 N64-native F2.

This is not yet candidate-faithful inference-numerics evidence: target INT2/INT4
fake quantization, integer recurrence, KV quantization, and target LUT behavior
remain to be added before quality results become Pareto-join eligible.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from f2_dense_quant import (
    fake_quantize_activation_observed,
    fake_quantize_int16_channels_observed,
    fake_quantize_residual_add_observed,
    fake_quantize_rmsnorm_observed,
    fake_quantize_silu_observed,
    fake_quantized_linear_observed,
)
from f2_embedding import fake_quantize_embedding_lookup_observed
from f2_output_head import fake_quantize_output_head_observed
from f2_fake_quant import (
    fake_quantize_attention_scores_q8_8_observed,
    fake_quantize_attention_value_mix_observed,
    fake_quantize_causal_attention_probabilities_q15,
    fake_quantize_proposal_tanh_q14,
    fake_quantize_recurrent_update,
    fake_quantize_sigmoid_q15,
)


@dataclass(frozen=True)
class F2Config:
    vocab_size: int = 32768
    dim: int = 384
    layers: int = 20
    ffn_dim: int = 768
    recurrent_dim: int = 768
    query_heads: int = 6
    kv_heads: int = 1
    head_dim: int = 64
    conv_kernel: int = 4
    head_rank: int = 128
    max_context: int = 512
    numeric_mode: str = "float"

    def layer_types(self) -> tuple[str, ...]:
        if self.layers != 20:
            raise ValueError("F2 v1 requires exactly 20 logical blocks")
        return ("recurrent", "recurrent", "recurrent", "attention") * 5


def _init_linear(layer: nn.Linear, std: float = 0.02) -> nn.Linear:
    layer.weight = mx.random.normal(layer.weight.shape) * std
    if "bias" in layer:
        layer.bias = mx.zeros_like(layer.bias)
    return layer






def _uses_dense_contract(numeric_mode: str) -> bool:
    return numeric_mode in {"dense_contract", "integration_contract"}


def _uses_recurrent_contract(numeric_mode: str) -> bool:
    return numeric_mode in {"recurrent_contract", "integration_contract"}

def _linear_forward(
    layer: nn.Linear,
    x: mx.array,
    bits: int,
    numeric_mode: str,
    *,
    requantize_output: bool = True,
    int16_bias: bool = False,
) -> mx.array:
    if not _uses_dense_contract(numeric_mode):
        return layer(x)
    y = fake_quantized_linear_observed(
        x,
        layer.weight,
        bits,
        requantize_output=False,
    )
    if "bias" in layer:
        bias = layer.bias
        if numeric_mode == "integration_contract" and int16_bias:
            bias = fake_quantize_int16_channels_observed(bias)
        y = y + bias
    if requantize_output:
        y = fake_quantize_activation_observed(y)
    return y





def _recurrent_output_product(
    output_gate: mx.array,
    state: mx.array,
    numeric_mode: str,
) -> mx.array:
    product = output_gate * state
    if numeric_mode == "integration_contract":
        product = fake_quantize_activation_observed(product)
    return product

def _norm_forward(norm: nn.RMSNorm, x: mx.array, numeric_mode: str) -> mx.array:
    if numeric_mode == "integration_contract":
        return fake_quantize_rmsnorm_observed(x, norm.weight, epsilon=1.0e-5)
    return norm(x)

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


class F2Attention(nn.Module):
    def __init__(self, cfg: F2Config):
        super().__init__()
        if cfg.query_heads * cfg.head_dim != cfg.dim:
            raise ValueError("F2 query heads must cover the residual width")
        if cfg.query_heads % cfg.kv_heads:
            raise ValueError("F2 GQA query heads must divide by KV heads")
        self.cfg = cfg
        self.q_proj = _init_linear(
            nn.Linear(cfg.dim, cfg.query_heads * cfg.head_dim, bias=False)
        )
        self.k_proj = _init_linear(
            nn.Linear(cfg.dim, cfg.kv_heads * cfg.head_dim, bias=False)
        )
        self.v_proj = _init_linear(
            nn.Linear(cfg.dim, cfg.kv_heads * cfg.head_dim, bias=False)
        )
        self.out_proj = _init_linear(nn.Linear(cfg.dim, cfg.dim, bias=False))

    def __call__(self, x: mx.array) -> mx.array:
        batch, length, _ = x.shape
        cfg = self.cfg
        q = _linear_forward(
            self.q_proj, x, 4, cfg.numeric_mode
        ).reshape(
            batch, length, cfg.query_heads, cfg.head_dim
        ).transpose(0, 2, 1, 3)
        k = _linear_forward(
            self.k_proj, x, 4, cfg.numeric_mode
        ).reshape(
            batch, length, cfg.kv_heads, cfg.head_dim
        ).transpose(0, 2, 1, 3)
        v = _linear_forward(
            self.v_proj, x, 4, cfg.numeric_mode
        ).reshape(
            batch, length, cfg.kv_heads, cfg.head_dim
        ).transpose(0, 2, 1, 3)
        positions = mx.arange(length)
        q = _apply_rope(q, positions, cfg.head_dim)
        k = _apply_rope(k, positions, cfg.head_dim)
        repeats = cfg.query_heads // cfg.kv_heads
        if cfg.numeric_mode == "integration_contract":
            scores = fake_quantize_attention_scores_q8_8_observed(q, k)
            probs = fake_quantize_causal_attention_probabilities_q15(scores)
            mixed = fake_quantize_attention_value_mix_observed(probs, v)
        else:
            k = mx.repeat(k, repeats, axis=1)
            v = mx.repeat(v, repeats, axis=1)
            scores = mx.matmul(q, k.swapaxes(-1, -2)) / math.sqrt(cfg.head_dim)
            causal = mx.triu(
                mx.full((length, length), -1.0e9, dtype=mx.float32), k=1
            )
            probs = mx.softmax(scores + causal[None, None, :, :], axis=-1)
            mixed = mx.matmul(probs, v)
        mixed = mixed.transpose(0, 2, 1, 3)
        return _linear_forward(
            self.out_proj,
            mixed.reshape(batch, length, cfg.dim),
            4,
            cfg.numeric_mode,
        )


class F2RecurrentMixer(nn.Module):
    """Float reference for the F2 bounded convex diagonal recurrence."""

    def __init__(self, cfg: F2Config):
        super().__init__()
        self.cfg = cfg
        # Biases are intentional and part of the F2 parameter ledger.
        self.in_proj = _init_linear(
            nn.Linear(cfg.dim, 3 * cfg.recurrent_dim, bias=True)
        )
        self.conv_kernel = mx.random.normal(
            (cfg.recurrent_dim, cfg.conv_kernel)
        ) * 0.02
        self.conv_bias = mx.zeros((cfg.recurrent_dim,))
        self.out_proj = _init_linear(
            nn.Linear(cfg.recurrent_dim, cfg.dim, bias=False)
        )

    def __call__(self, x: mx.array) -> mx.array:
        batch, length, _ = x.shape
        projected = _linear_forward(
            self.in_proj,
            x,
            4,
            self.cfg.numeric_mode,
            int16_bias=True,
        )
        candidate, update_logit, output_logit = mx.split(
            projected, 3, axis=-1
        )
        padded = mx.pad(
            candidate,
            ((0, 0), (self.cfg.conv_kernel - 1, 0), (0, 0)),
        )
        if self.cfg.numeric_mode == "integration_contract":
            conv_kernel = fake_quantize_int16_channels_observed(self.conv_kernel)
            conv_bias = fake_quantize_int16_channels_observed(self.conv_bias)
        else:
            conv_kernel = self.conv_kernel
            conv_bias = self.conv_bias
        convolved = mx.zeros_like(candidate)
        for tap in range(self.cfg.conv_kernel):
            convolved = (
                convolved
                + padded[:, tap : tap + length, :]
                * conv_kernel[:, tap][None, None, :]
            )
        convolved = convolved + conv_bias[None, None, :]
        if self.cfg.numeric_mode == "integration_contract":
            convolved = fake_quantize_activation_observed(convolved)
        if _uses_recurrent_contract(self.cfg.numeric_mode):
            proposal = fake_quantize_proposal_tanh_q14(convolved)
        else:
            proposal = mx.tanh(convolved)
        if _uses_recurrent_contract(self.cfg.numeric_mode):
            update = None
            output_gate = fake_quantize_sigmoid_q15(output_logit)
        elif self.cfg.numeric_mode in {"float", "dense_contract"}:
            update = mx.sigmoid(update_logit)
            output_gate = mx.sigmoid(output_logit)
        else:
            raise ValueError(f"unsupported F2 numeric mode {self.cfg.numeric_mode!r}")

        state = mx.zeros((batch, self.cfg.recurrent_dim), dtype=x.dtype)
        outputs = []
        for position in range(length):
            if _uses_recurrent_contract(self.cfg.numeric_mode):
                state = fake_quantize_recurrent_update(
                    state,
                    proposal[:, position, :],
                    update_logit[:, position, :],
                )
            else:
                gate = update[:, position, :]
                state = (1.0 - gate) * state + gate * proposal[:, position, :]
            outputs.append(
                _recurrent_output_product(
                    output_gate[:, position, :],
                    state,
                    self.cfg.numeric_mode,
                )
            )
        mixed = mx.stack(outputs, axis=1)
        return _linear_forward(
            self.out_proj,
            mixed,
            4,
            self.cfg.numeric_mode,
        )


class F2SwiGLU(nn.Module):
    def __init__(self, cfg: F2Config):
        super().__init__()
        self.cfg = cfg
        self.gate = _init_linear(nn.Linear(cfg.dim, cfg.ffn_dim, bias=False))
        self.up = _init_linear(nn.Linear(cfg.dim, cfg.ffn_dim, bias=False))
        self.down = _init_linear(nn.Linear(cfg.ffn_dim, cfg.dim, bias=False))

    def __call__(self, x: mx.array) -> mx.array:
        gate = _linear_forward(self.gate, x, 2, self.cfg.numeric_mode)
        up = _linear_forward(self.up, x, 2, self.cfg.numeric_mode)
        if self.cfg.numeric_mode == "integration_contract":
            gated = fake_quantize_silu_observed(gate)
        else:
            gated = nn.silu(gate)
        product = gated * up
        if _uses_dense_contract(self.cfg.numeric_mode):
            product = fake_quantize_activation_observed(product)
        return _linear_forward(
            self.down,
            product,
            2,
            self.cfg.numeric_mode,
        )


class F2Block(nn.Module):
    def __init__(self, cfg: F2Config, layer_type: str):
        super().__init__()
        self.cfg = cfg
        self.operator_norm = nn.RMSNorm(cfg.dim, eps=1e-5)
        if layer_type == "recurrent":
            self.mixer = F2RecurrentMixer(cfg)
        elif layer_type == "attention":
            self.mixer = F2Attention(cfg)
        else:
            raise ValueError(f"unsupported F2 layer type {layer_type!r}")
        self.ffn_norm = nn.RMSNorm(cfg.dim, eps=1e-5)
        self.feed_forward = F2SwiGLU(cfg)

    def __call__(self, x: mx.array) -> mx.array:
        operator_input = _norm_forward(
            self.operator_norm, x, self.cfg.numeric_mode
        )
        mixer_output = self.mixer(operator_input)
        if self.cfg.numeric_mode == "integration_contract":
            x = fake_quantize_residual_add_observed(x, mixer_output)
        else:
            x = x + mixer_output

        ffn_input = _norm_forward(self.ffn_norm, x, self.cfg.numeric_mode)
        ffn_output = self.feed_forward(ffn_input)
        if self.cfg.numeric_mode == "integration_contract":
            return fake_quantize_residual_add_observed(x, ffn_output)
        return x + ffn_output


class F2LM(nn.Module):
    def __init__(self, cfg: F2Config = F2Config()):
        super().__init__()
        self.cfg = cfg
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.embedding.weight = mx.random.normal(self.embedding.weight.shape) * 0.02
        self.layers = [F2Block(cfg, kind) for kind in cfg.layer_types()]
        self.final_norm = nn.RMSNorm(cfg.dim, eps=1e-5)
        self.head_u = _init_linear(nn.Linear(cfg.dim, cfg.head_rank, bias=False))
        self.head_v = _init_linear(
            nn.Linear(cfg.head_rank, cfg.vocab_size, bias=False)
        )

    def __call__(self, token_ids: mx.array) -> mx.array:
        if self.cfg.numeric_mode == "integration_contract":
            x = fake_quantize_embedding_lookup_observed(
                self.embedding.weight,
                token_ids,
            )
        else:
            x = self.embedding(token_ids)
        for layer in self.layers:
            x = layer(x)
        x = _norm_forward(self.final_norm, x, self.cfg.numeric_mode)
        if self.cfg.numeric_mode == "integration_contract":
            return fake_quantize_output_head_observed(
                x,
                self.head_u.weight,
                self.head_v.weight,
            )
        if self.cfg.numeric_mode == "dense_contract":
            bottleneck = _linear_forward(
                self.head_u,
                x,
                4,
                self.cfg.numeric_mode,
            )
            return _linear_forward(
                self.head_v,
                bottleneck,
                4,
                self.cfg.numeric_mode,
                requantize_output=False,
            )
        return self.head_v(self.head_u(x))


def parameter_count(model: F2LM) -> int:
    return sum(
        int(parameter.size)
        for _, parameter in tree_flatten(model.parameters())
    )
