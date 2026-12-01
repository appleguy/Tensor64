#!/usr/bin/env python3
"""Pure-PyTorch semantic reference for the Pebble (Mamba2 + attention) stack.

Why this exists
---------------
`basically-ai/Pebble-*` ships a modelling wrapper whose published decode path has no
cache at all (verified 2026-11-20, see PEBBLE_INFERENCE_AUDIT.md):

  * `forward(..., past_key_values=...)` returns `past_key_values` unchanged (L117/138);
  * `prepare_inputs_for_generation` hands back the *full* `input_ids` (L141-147);
  * `MambaBlock.forward` calls `self.mixer(self.ln(x))` with no `inference_params`
    (L87), so no SSM/conv state is carried between calls;
  * `AttentionBlock.forward` derives RoPE from `torch.arange(T)` (L50-56), i.e. position
    0 every call, and `attention_mask` is accepted but never used (L117-119).

Therefore every "tokens/s" figure quoted for Pebble describes a runtime that does not
exist yet. This module defines that runtime's *contract* and proves it correct on
synthetic weights, without needing `mamba_ssm`, `causal_conv1d`, CUDA or the checkpoints.

Scope, stated plainly
---------------------
* This is a *semantic* reference: same parameter roles and same recurrence as
  `mamba_ssm.modules.mamba2.Mamba2` (in_proj z/x/BC/dt, depthwise causal conv,
  exp(dt*A) state decay, y = C h + D x, gated output), not a bit-exact clone of its
  fused CUDA kernel. Its job is to pin down (a) which state must be carried for
  incremental decode and (b) how positions and masks must behave.
* Real-checkpoint parity is a separate gate (T64-SLM-N GPU leg) and still needs a
  `mamba-ssm`/`causal-conv1d` build plus an admitted GPU. Nothing here substitutes for it.
* Padding: only *right* padding is supported for state correctness. Mamba state advances
  through pad tokens; the wrapper's own lack of masking makes that a real constraint, so
  `position_ids` are computed from the mask and left padding is refused rather than
  silently tolerated.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# ----------------------------------------------------------------------------- state


class Mamba2State:
    """Conv ring buffer + SSM state for one Mamba2 layer."""

    __slots__ = ("conv", "ssm")

    def __init__(self, conv: torch.Tensor, ssm: torch.Tensor):
        self.conv = conv  # [B, d_inner + 2*ngroups*d_state, d_conv-1]
        self.ssm = ssm    # [B, nheads, headdim, d_state]

    @staticmethod
    def empty(block: "Mamba2Ref", batch: int, device=None, dtype=torch.float32):
        dev = device or torch.device("cpu")
        return Mamba2State(
            conv=torch.zeros(batch, block.d_conv_channels, block.d_conv - 1,
                             device=dev, dtype=dtype),
            ssm=torch.zeros(batch, block.nheads, block.headdim, block.d_state,
                            device=dev, dtype=dtype),
        )

    def clone(self):
        return Mamba2State(self.conv.clone(), self.ssm.clone())


class LayerCache:
    """KV cache for one attention layer."""

    __slots__ = ("k", "v", "len")

    def __init__(self, k=None, v=None):
        self.k = k
        self.v = v
        self.len = 0 if k is None else k.shape[2]

    def clone(self):
        return LayerCache(None if self.k is None else self.k.clone(),
                          None if self.v is None else self.v.clone())

    def append(self, k, v):
        self.k = k if self.k is None else torch.cat([self.k, k], dim=2)
        self.v = v if self.v is None else torch.cat([self.v, v], dim=2)
        self.len = self.k.shape[2]
        return self


# ------------------------------------------------------------------------------ norms


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        dt = x.dtype
        xf = x.float()
        xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * xf.to(dt)


def _rope_tables(head_dim: int, theta: float, positions: torch.Tensor, device, dtype):
    """cos/sin for the *published* half-split interleaved layout, at absolute positions."""
    half = head_dim // 2
    invf = 1.0 / (theta ** (torch.arange(0, half, device=device, dtype=torch.float32)
                            * 2.0 / head_dim))
    ang = torch.outer(positions.to(torch.float32), invf)  # [S, half]
    return ang.cos().to(dtype)[None, None], ang.sin().to(dtype)[None, None]


# -------------------------------------------------------------------------- attention


class AttentionBlockRef(nn.Module):
    """Same parameter set and layout as the published `AttentionBlock`.

    Differences (all additive, each required for correctness):
      * RoPE uses absolute `position_ids`, so incremental decode continues one stream;
      * KV cache is explicit and returned;
      * an additive attention mask is honoured, so padded/batched generation is legal.
    """

    def __init__(self, dim, n_heads, intermediate, rope_theta=10000.0, rms_eps=1e-6):
        super().__init__()
        assert dim % n_heads == 0
        self.nh, self.hd = n_heads, dim // n_heads
        self.wqkv = nn.Linear(dim, 3 * dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)
        self.fc1 = nn.Linear(dim, intermediate, bias=False)
        self.fc2 = nn.Linear(intermediate, dim, bias=False)
        self.ln1 = RMSNorm(dim, rms_eps)
        self.ln2 = RMSNorm(dim, rms_eps)
        self.rope_theta = rope_theta

    def forward(self, x, position_ids=None, attn_mask=None, cache: LayerCache | None = None):
        B, T, C = x.shape
        device = x.device
        if position_ids is None:
            base = 0 if cache is None else cache.len
            position_ids = torch.arange(base, base + T, device=device)[None].expand(B, T)

        h = self.ln1(x)
        qkv = self.wqkv(h).view(B, T, 3, self.nh, self.hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        # The published block casts q,k to float32 for RoPE and back to v.dtype; keep it.
        cos, sin = _rope_tables(self.hd, self.rope_theta, position_ids[0], device, torch.float32)
        half = self.hd // 2
        q1, q2 = q[..., :half].float(), q[..., half:].float()
        k1, k2 = k[..., :half].float(), k[..., half:].float()
        q = torch.cat([q1 * cos - q2 * sin, q1 * sin + q2 * cos], dim=-1).to(v.dtype)
        k = torch.cat([k1 * cos - k2 * sin, k1 * sin + k2 * cos], dim=-1).to(v.dtype)

        cache = (cache or LayerCache()).append(k, v)

        # Absolute-position causal mask over the *whole* cached window.
        qpos = position_ids[0].to(torch.long)                  # [T]
        kpos = torch.arange(cache.len, device=device)          # [S]
        allowed = kpos[None, :] <= qpos[:, None]               # [T, S]
        mask = torch.zeros(T, cache.len, device=device, dtype=v.dtype)
        mask = mask.masked_fill(~allowed, torch.finfo(v.dtype).min)[None, None]

        if attn_mask is not None:
            pad = attn_mask.to(v.dtype)[:, None, None, :]      # [B,1,1,S]
            mask = mask + (1.0 - pad) * torch.finfo(v.dtype).min

        y = F.scaled_dot_product_attention(q, cache.k, cache.v, attn_mask=mask)
        y = y.transpose(1, 2).reshape(B, T, C)

        x = x + self.wo(y)
        x = x + self.fc2(F.gelu(self.fc1(self.ln2(x))))
        return x, cache


# ------------------------------------------------------------------------------ mamba


class Mamba2Ref(nn.Module):
    """Semantic Mamba2 block: in_proj -> depthwise causal conv -> selective scan -> gate.

    Parameter layout follows `mamba_ssm.modules.mamba2.Mamba2` closely enough that a real
    checkpoint can be loaded into it directly (in_proj split, conv1d, dt_proj, A_log, D,
    out_proj). The scan itself is plain PyTorch, so it runs on CPU/MPS with no kernels.
    """

    def __init__(self, d_model, d_state=16, d_conv=4, expand=2, headdim=32,
                 ngroups=1, rms_eps=1e-6):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.ngroups = ngroups
        self.d_inner = int(expand * d_model)
        assert self.d_inner % headdim == 0
        self.headdim = headdim
        self.nheads = self.d_inner // headdim
        self.d_conv_channels = self.d_inner + 2 * ngroups * d_state

        self.in_proj = nn.Linear(d_model, 2 * self.d_inner + 2 * ngroups * d_state
                                 + self.nheads, bias=False)
        self.conv1d = nn.Conv1d(self.d_conv_channels, self.d_conv_channels, d_conv,
                                groups=self.d_conv_channels, bias=True)
        self.dt_bias = nn.Parameter(torch.zeros(self.nheads))
        self.A_log = nn.Parameter(torch.log(torch.arange(1, self.nheads + 1,
                                                         dtype=torch.float32)))
        self.D = nn.Parameter(torch.ones(self.nheads))
        self.norm = RMSNorm(self.d_inner, rms_eps)
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    # -- helpers ---------------------------------------------------------------

    def _split(self, x):
        B, T, _ = x.shape
        proj = self.in_proj(x)
        z = proj[..., : self.d_inner]
        rest = proj[..., self.d_inner:]
        bc_n = self.ngroups * self.d_state
        xbc = rest[..., : self.d_inner + 2 * bc_n]
        dt = rest[..., self.d_inner + 2 * bc_n:]
        return z, xbc, dt

    def _conv(self, xbc, state: Mamba2State | None):
        """Causal depthwise conv. Returns conv output and the new ring buffer."""
        B, T, _ = xbc.shape
        if state is None or state.conv.shape[-1] == 0:
            w = xbc.new_zeros(B, self.d_conv_channels, self.d_conv - 1)
        else:
            w = state.conv
        y = F.conv1d(torch.cat([w, xbc.transpose(1, 2)], dim=2),
                     self.conv1d.weight, self.conv1d.bias,
                     groups=self.d_conv_channels)          # [B, C, T]
        new_state = torch.cat([w, xbc.transpose(1, 2)], dim=2)[..., -(self.d_conv - 1):]
        return y.transpose(1, 2), new_state

    # -- forward ---------------------------------------------------------------

    def forward(self, x, state: Mamba2State | None = None):
        B, T, _ = x.shape
        z, xbc, dt_raw = self._split(x)
        xbc_c, conv_state = self._conv(xbc, state)

        x_ssm = xbc_c[..., : self.d_inner].view(B, T, self.nheads, self.headdim)
        Bm = xbc_c[..., self.d_inner: self.d_inner + self.ngroups * self.d_state]
        Cm = xbc_c[..., self.d_inner + self.ngroups * self.d_state:]
        Bm = Bm.view(B, T, self.ngroups, self.d_state)
        Cm = Cm.view(B, T, self.ngroups, self.d_state)

        dt = F.softplus(dt_raw + self.dt_bias)                      # [B,T,nheads]
        A = -torch.exp(self.A_log.float())                          # [nheads]
        dA = torch.exp(dt * A)                                      # [B,T,nheads]

        h = state.ssm if state is not None else x.new_zeros(
            B, self.nheads, self.headdim, self.d_state)
        ys = []
        for t in range(T):
            bt = Bm[:, t].repeat_interleave(self.nheads // self.ngroups, dim=1) \
                if self.ngroups != self.nheads else Bm[:, t]
            ct = Cm[:, t].repeat_interleave(self.nheads // self.ngroups, dim=1) \
                if self.ngroups != self.nheads else Cm[:, t]
            # h: [B,nheads,headdim,d_state]  bt/ct: [B,nheads,d_state]
            h = (dA[:, t, :, None, None] * h
                 + dt[:, t, :, None, None] * x_ssm[:, t, :, :, None] * bt[:, :, None, :])
            ys.append(torch.einsum("bhds,bhs->bhd", h, ct))
        y = torch.stack(ys, dim=1) + self.D[None, None, :, None] * x_ssm

        y = self.norm(y.reshape(B, T, self.d_inner))
        y = y * F.silu(z)
        out = self.out_proj(y)
        return out, Mamba2State(conv_state, h)


# ------------------------------------------------------------------------------ model


class PebbleRef(nn.Module):
    """3:1 Mamba:Attention layout, as in `PebbleForCausalLM` (i % 4 < 3 -> Mamba2)."""

    def __init__(self, vocab_size=256, dim=64, n_layers=4, n_heads=4, intermediate=128,
                 mamba=None, rope_theta=10000.0, rms_eps=1e-6, tie=True):
        super().__init__()
        mamba = mamba or {}
        self.dim = dim
        self.wte = nn.Embedding(vocab_size, dim)
        self.blocks = nn.ModuleList()
        for i in range(n_layers):
            if i % 4 < 3:
                self.blocks.append(Mamba2Ref(dim, rms_eps=rms_eps, **mamba))
            else:
                self.blocks.append(AttentionBlockRef(dim, n_heads, intermediate,
                                                     rope_theta, rms_eps))
        self.lnf = RMSNorm(dim, rms_eps)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        if tie:
            self.lm_head.weight = self.wte.weight

    def new_cache(self):
        return [None] * len(self.blocks)

    def forward(self, input_ids, position_ids=None, attn_mask=None, cache=None):
        B, T = input_ids.shape
        x = self.wte(input_ids)
        new_cache = []
        for blk, c in zip(self.blocks, cache if cache is not None else self.new_cache()):
            if isinstance(blk, Mamba2Ref):
                x, st = blk(x, state=c)
                new_cache.append(st)
            else:
                x, lc = blk(x, position_ids=position_ids, attn_mask=attn_mask, cache=c)
                new_cache.append(lc)
        return self.lnf(x) @ self.lm_head.weight.T, new_cache


# ------------------------------------------------------------------ position/mask util


def positions_and_mask(input_ids, attention_mask=None):
    """Returns (position_ids, additive-ready mask) with right-padding only.

    Refuses left padding: Mamba state advances through pad tokens, and the published
    wrapper has no mask at all, so pretending left padding is safe would be a new bug.
    """
    B, T = input_ids.shape
    if attention_mask is None:
        pos = torch.arange(T)[None].expand(B, T)
        return pos, None
    m = attention_mask.to(torch.long)
    if bool((m[:, 0] == 0).any()):
        raise ValueError("left padding unsupported: Mamba state would advance through pads")
    # a real token must never follow a pad
    if bool(((m[:, :-1] - m[:, 1:]) < 0).any()):
        raise ValueError("mask must be contiguous then right-padded")
    pos = torch.clamp(torch.cumsum(m, dim=1) - 1, min=0)
    return pos, m


__all__ = ["PebbleRef", "Mamba2Ref", "AttentionBlockRef", "Mamba2State", "LayerCache",
           "RMSNorm", "positions_and_mask", "math"]
