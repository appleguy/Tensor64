"""F2 training probe with exact recurrent-state/gate forward numerics only.

This is an intermediate QAT probe, not candidate-exact F2. Recurrent update
state is Q14, gates use the exact Q8.8→Q15 sigmoid LUT, and recurrent proposals
use the exact doubled-sigmoid Q8.8→Q14 tanh LUT. Dense weights/activations,
attention, KV storage, and output numerics remain float unless separately
instrumented.
"""

from __future__ import annotations

import math

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

from f2_fake_quant import (
    fake_quantize_proposal_tanh_q14,
    fake_quantize_recurrent_update,
    fake_quantize_sigmoid_q15,
)
from f2_model import F2Attention, F2Config, F2SwiGLU, _init_linear


class F2PartialNumericsRecurrentMixer(nn.Module):
    def __init__(self, cfg: F2Config):
        super().__init__()
        self.cfg = cfg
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
        candidate, update_logit, output_logit = mx.split(
            self.in_proj(x), 3, axis=-1
        )
        padded = mx.pad(
            candidate,
            ((0, 0), (self.cfg.conv_kernel - 1, 0), (0, 0)),
        )
        convolved = mx.zeros_like(candidate)
        for tap in range(self.cfg.conv_kernel):
            convolved = (
                convolved
                + padded[:, tap : tap + length, :]
                * self.conv_kernel[:, tap][None, None, :]
            )
        convolved = convolved + self.conv_bias[None, None, :]

        proposal = fake_quantize_proposal_tanh_q14(convolved)
        output_gate = fake_quantize_sigmoid_q15(output_logit)

        state = mx.zeros((batch, self.cfg.recurrent_dim), dtype=x.dtype)
        outputs = []
        for position in range(length):
            state = fake_quantize_recurrent_update(
                state,
                proposal[:, position, :],
                update_logit[:, position, :],
            )
            outputs.append(output_gate[:, position, :] * state)
        return self.out_proj(mx.stack(outputs, axis=1))


class F2PartialNumericsBlock(nn.Module):
    def __init__(self, cfg: F2Config, layer_type: str):
        super().__init__()
        self.operator_norm = nn.RMSNorm(cfg.dim, eps=1e-5)
        if layer_type == "recurrent":
            self.mixer = F2PartialNumericsRecurrentMixer(cfg)
        elif layer_type == "attention":
            self.mixer = F2Attention(cfg)
        else:
            raise ValueError(f"unsupported F2 layer type {layer_type!r}")
        self.ffn_norm = nn.RMSNorm(cfg.dim, eps=1e-5)
        self.feed_forward = F2SwiGLU(cfg)

    def __call__(self, x: mx.array) -> mx.array:
        x = x + self.mixer(self.operator_norm(x))
        return x + self.feed_forward(self.ffn_norm(x))


class F2PartialNumericsLM(nn.Module):
    def __init__(self, cfg: F2Config = F2Config()):
        super().__init__()
        self.cfg = cfg
        self.embedding = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.embedding.weight = mx.random.normal(self.embedding.weight.shape) * 0.02
        self.layers = [
            F2PartialNumericsBlock(cfg, kind) for kind in cfg.layer_types()
        ]
        self.final_norm = nn.RMSNorm(cfg.dim, eps=1e-5)
        self.head_u = _init_linear(nn.Linear(cfg.dim, cfg.head_rank, bias=False))
        self.head_v = _init_linear(
            nn.Linear(cfg.head_rank, cfg.vocab_size, bias=False)
        )

    def __call__(self, token_ids: mx.array) -> mx.array:
        x = self.embedding(token_ids)
        for layer in self.layers:
            x = layer(x)
        x = self.final_norm(x)
        return self.head_v(self.head_u(x))


def parameter_count(model: F2PartialNumericsLM) -> int:
    return sum(int(value.size) for _, value in tree_flatten(model.parameters()))
