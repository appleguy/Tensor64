#!/usr/bin/env python3
"""T64-CS Hybrid ("Continuous Streaming") candidate architecture.

Topology (co-designed against the physical N64 + SC64 measurements in
docs/HANDOFF_ML_CODESIGN_AND_ARCHITECTURE_2026-10-11.md):

- RDRAM-resident looped core: 4 physical pre-norm blocks (GQA attention +
  small shared SwiGLU FFN) iterated 3 times = 12 effective steps, with an
  additive per-step embedding.
- Cart-streamed routed experts: each physical layer owns a pool of E SwiGLU
  experts kept in SC64 SDRAM.  The pool is shared across loops, but every
  effective step has its own router, so loops can select different experts
  (MoEUT-style sharing; Csordas et al., NeurIPS 2024).
- Pre-attention gating: the router for step s reads the residual stream
  *before* attention, so the PI DMA for the selected experts overlaps the
  attention + shared-FFN compute of the same step (Pre-gated MoE idea;
  Hwang et al., ISCA 2024).
- MicroSD engram: two hashed n-gram tables (bigram, trigram).  Slot address
  depends only on token ids, so both 512 B reads (256 x fp16 each) can be
  issued as soon as the token is known and fully overlap the forward pass.
  The retrieved vector is injected through a context-aware scalar gate
  after the first effective step (Engram conditional memory; DeepSeek 2026).

The hash is defined with uint32 wraparound arithmetic so the N64 runtime can
reproduce it exactly (see `ngram_slot_ids`).
"""

from __future__ import annotations

import contextlib
import math
import random
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.t64_quality import moe_lookahead as mla
from experiments.t64_quality.qat_scales import qat_quantizer, qat_forward, set_qat_scale
from experiments.t64_quality.model import (
    RMSNorm,
    apply_rotary_pos_emb,
    RotaryEmbedding,
    T64Q1Attention,
    T64Q1Config,
    fake_quantize_tile_int4,
)

# Physical constants (measured on SC64A9NQ69, see handoff section 2).
PI_BYTES_PER_SEC = 13.99e6
SD_SLOT_READ_SEC = 793e-6
MIN_DMA_SLAB_BYTES = 16 * 1024
PI_BYTES_PER_SEC_PIPELINE = 11.7e6  # measured in the double-buffered T64-Q1 decoder (U23-Q1 / 20261010 run)
RSP_TICKS_PER_MAC_INT4 = 0.355  # b1_q14 INT4 GEMV, physical (U23-Q1)
COUNT_HZ = 46.875e6  # VR4300 COUNT register rate
CPU_LAYER_OVERHEAD_SEC = 0.040  # T64-Q1 decoder epilogue + non-GEMV work per layer (current kernels, approximate)

# uint32 multiplicative-xor hash constants (shared with the N64 runtime).
_H2 = (0x9E3779B1, 0x85EBCA77)
_H3 = (0xC2B2AE3D, 0x27D4EB2F, 0x165667B1)
_U32 = 0xFFFFFFFF


@dataclass
class T64CSConfig:
    vocab_size: int = 8192
    d_model: int = 512
    n_heads: int = 8
    n_kv_heads: int = 2
    head_dim: int = 64
    max_seq_len: int = 512
    rope_base: float = 10000.0
    rms_norm_eps: float = 1e-6
    n_physical_layers: int = 4
    loops: int = 3
    shared_ffn_hidden: int = 512
    num_experts: int = 32
    expert_ffn_hidden: int = 384
    top_k: int = 2
    capacity_factor: float = 1.5
    engram_slots: int = 524287  # Mersenne prime 2^19 - 1
    engram_dim: int = 256  # per table; 256 x fp16 = one 512 B SD sector
    engram_after_step: int = 0  # inject after effective step 0
    use_moe: bool = True
    use_engram: bool = True
    core_resident: bool = True  # False: each core group is PI-streamed once per token, then looped in RDRAM
    n_groups: int = 1  # distinct core groups run in sequence, each looped `loops` times (streamed "ping-pong" cores)
    route_mode: str = "per_step"  # "per_step": router every step; "per_layer": route at loop 0, reuse experts in later loops
    kv_share_loops: bool = False  # loops > 0 attend over loop-0 K/V of the same block (KV memory / loops)
    train_loops_min: int = 0  # > 0: sample loops in [train_loops_min, loops] per training batch (elastic depth)
    train_loops_mean: float = 0.0  # > 0: Poisson(mean) loop sampling (clipped) instead of uniform
    # Random-depth training: (lo, hi) samples loops per batch in [lo, hi]; hi must equal `loops` (eval default).
    # loops_train_dist "uniform" or "geometric" (truncated, p=0.5, mass concentrated on shallow depths). None = unchanged.
    loops_train_range: Optional[Tuple[int, int]] = None
    loops_train_dist: str = "uniform"
    loop_inject: bool = False  # re-inject the token embedding at each later loop through a zero-init learned gate
    # Optional group-specific recurrence. [4, 5] with two groups of two
    # physical blocks is 18 effective steps, but only 4 unique core blocks.
    # The legacy None path produces bit-identical weights/indices/outputs.
    loops_per_group: Optional[Tuple[int, ...]] = None
    # Factorized output head: logits = (x @ head_a[d, r]) @ head_b[r, V], untied from the embedding.
    # None (default) keeps the tied-embedding head and a byte-identical state_dict/forward.
    head_rank: Optional[int] = None
    # Reuse factorized-head weights for input lookup: embedding[t] = head_b[:, t] @ head_a.T.
    # Requires head_rank; default False preserves the historical dense input embedding.
    head_tied_input: bool = False
    # Engram v2 spec dict (see engram_v2.py: orders, heads, d_head, rows, table_bits, seed). None (default) =
    # legacy behavior with identical state_dict/forward. Independent of use_engram (set use_engram=False).
    engram_v2: Optional[dict] = None
    # Prefetchable MoE routing (experiments/t64_quality/moe_lookahead.py).  "current" = legacy behaviour
    # (no extra parameters, byte-identical forward).  "prev_token" / "early_layer": see that module.
    moe_route_source: str = "current"
    moe_route_detach: bool = True   # prev_token: earlier fixed-point passes run without grad
    moe_prev_passes: int = 3        # prev_token: fixed-point passes (>= 2)
    moe_telemetry: bool = False     # fill model.moe_telemetry + scalar last_stats (any route source)
    # top_k=1 only: keep the raw softmax gate prob instead of renormalising it to exactly 1.0, which cuts the router off
    # from the task loss (W5 MoE fault diagnosis 93f0403, arm D). Default False = legacy, byte-identical forward.
    moe_top1_raw_gate: bool = False
    # top_k=1 only: straight-through gate, value exactly 1.0 (p / p.detach()) with the router still trained by the task loss.
    # Used for upcycled experts so no x E rescale of the expert output is needed (principal review 5da30ee, change 1).
    # Default False = legacy, byte-identical forward.
    moe_top1_st_gate: bool = False
    # Head-wise output gate (Qiu et al. 2025 "Gated Attention"): per query head, sigmoid(attn_norm(x) @ W_g[d, n_heads])
    # scales the SDPA output before o_proj. W_g stays FP (d x n_heads = 4096 MACs/step on N64). Default False = no
    # parameter, byte-identical state_dict/forward.
    attn_headwise_gate: bool = False
    # Exclude the configured PAD ID from dispatch slot occupancy, router aux
    # and the drop metric. Capacity size still uses the padded tensor extent.
    # ID 1 preserves the existing masked tokenizer ABI; D640 SFT uses ID 3.
    mask_padding_in_routing: bool = False
    routing_pad_id: int = 1

    @property
    def group_loop_counts(self) -> Tuple[int, ...]:
        if self.n_groups < 1 or self.n_physical_layers < 1 or self.loops < 1:
            raise ValueError("invalid grouped recurrence geometry")
        if self.loops_per_group is None:
            return (self.loops,) * self.n_groups
        counts = tuple(self.loops_per_group)
        if (len(counts) != self.n_groups or
            any(not isinstance(n, int) or isinstance(n, bool) or n < 1 or n > self.loops
                for n in counts)):
            raise ValueError("loops_per_group must contain per-group integers between 1 and loops")
        return counts

    @property
    def n_steps(self) -> int:
        return sum(self.group_loop_counts) * self.n_physical_layers

    @property
    def n_routers(self) -> int:
        return self.n_steps if self.route_mode == "per_step" else self.n_groups * self.n_physical_layers

    def attention_config(self) -> T64Q1Config:
        return T64Q1Config(
            vocab_size=self.vocab_size,
            d_model=self.d_model,
            n_layers=self.n_steps,
            n_heads=self.n_heads,
            n_kv_heads=self.n_kv_heads,
            head_dim=self.head_dim,
            ffn_hidden=self.shared_ffn_hidden,
            max_seq_len=self.max_seq_len,
            rope_base=self.rope_base,
            rms_norm_eps=self.rms_norm_eps,
        )


def bf16_autocast(device: torch.device):
    """bf16 autocast on CUDA; a no-op elsewhere (torch 2.3 MPS rejects autocast entirely)."""
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def no_autocast(device: torch.device):
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", enabled=False)
    return contextlib.nullcontext()


def ngram_slot_ids(
    input_ids: torch.Tensor,
    num_slots: int,
    sentinel: int,
    left_ctx: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Bigram/trigram slot ids for every position.

    left_ctx: optional (b, 2) tokens preceding input_ids[:, 0]; missing history
    uses `sentinel` (the N64 runtime does the same at context start).
    """
    # MPS 64-bit multiplicative/bitwise arithmetic silently differs from
    # CPU's exact uint32 wraparound. For hash slot identity, compute on CPU
    # and transfer the small integer index tensors back to MPS; neither
    # operation participates in autograd. All trained/inference backends
    # must agree before Engram may be promoted.
    if input_ids.device.type == "mps":
        with torch.no_grad():
            cpu2,cpu3 = ngram_slot_ids(input_ids.detach().cpu(), num_slots,
                                      sentinel,
                                      None if left_ctx is None else left_ctx.detach().cpu())
        return cpu2.to(input_ids.device), cpu3.to(input_ids.device)
    b, _ = input_ids.shape
    if left_ctx is None:
        left_ctx = torch.full((b, 2), sentinel, dtype=input_ids.dtype, device=input_ids.device)
    full = torch.cat([left_ctx.to(input_ids.dtype), input_ids], dim=1).long()
    t0 = full[:, 2:]
    t1 = full[:, 1:-1]
    t2 = full[:, :-2]
    h2 = ((t1 * _H2[0]) & _U32) ^ ((t0 * _H2[1]) & _U32)
    h3 = ((t2 * _H3[0]) & _U32) ^ ((t1 * _H3[1]) & _U32) ^ ((t0 * _H3[2]) & _U32)
    return h2 % num_slots, h3 % num_slots


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, hidden: int):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, hidden, bias=False)
        self.up_proj = nn.Linear(d_model, hidden, bias=False)
        self.down_proj = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor, qat: bool = False) -> torch.Tensor:
        q = qat_quantizer(self, fake_quantize_tile_int4) if qat else (lambda w: w)
        qg = qat_quantizer(self.gate_proj, q) if qat else q
        qu = qat_quantizer(self.up_proj, q) if qat else q
        qd = qat_quantizer(self.down_proj, q) if qat else q
        return F.linear(F.silu(F.linear(x, qg(self.gate_proj.weight))) * F.linear(x, qu(self.up_proj.weight)), qd(self.down_proj.weight))


def _fq_stacked(w: torch.Tensor, quantize=None) -> torch.Tensor:
    """INT4 tile fake-quant on stacked (E, in, out) weights using (out, in) tiles per expert."""
    e, din, dout = w.shape
    wt = w.transpose(1, 2).reshape(e * dout, din)
    return (quantize or fake_quantize_tile_int4)(wt).view(e, dout, din).transpose(1, 2)


def _expert_positions(flat_e: torch.Tensor, num_experts: int, static: bool) -> torch.Tensor:
    if static and num_experts >= 32:
        order = torch.argsort(flat_e, stable=True)
        sorted_e = flat_e[order]
        rank = torch.arange(flat_e.numel(), device=flat_e.device)
        starts = torch.cat((torch.ones_like(sorted_e[:1], dtype=torch.bool), sorted_e[1:] != sorted_e[:-1]))
        start_rank = torch.cummax(torch.where(starts, rank, 0), dim=0).values
        sorted_pos = rank - start_rank
        return torch.empty_like(sorted_pos).scatter(0, order, sorted_pos)
    counts = F.one_hot(flat_e, num_experts)
    if static:
        counts = counts.to(torch.int32)
    return (counts.cumsum(0) - 1).gather(1, flat_e.unsqueeze(1)).squeeze(1)


class StreamedExpertPool(nn.Module):
    """E SwiGLU experts of one physical layer, dispatched with per-expert capacity."""

    def __init__(self, d_model: int, hidden: int, num_experts: int):
        super().__init__()
        self.num_experts = num_experts
        self.hidden = hidden
        self.w_gate_up = nn.Parameter(torch.empty(num_experts, d_model, 2 * hidden))
        self.w_down = nn.Parameter(torch.empty(num_experts, hidden, d_model))
        self.dispatch_mode = "legacy"

    def forward(
        self,
        x: torch.Tensor,
        idx: torch.Tensor,
        weights: torch.Tensor,
        capacity: int,
        qat: bool = False,
        collect_stats: bool = True,
        valid: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """x: (N, d); idx/weights: (N, k).  Returns (N, d) output and dropped fraction.

        valid: optional (N,) bool mask; masked positions are never dispatched and the
        dropped fraction counts only unmasked assignments."""
        n, d = x.shape
        k = idx.shape[1]
        e = self.num_experts
        flat_e = idx.reshape(-1)
        flat_tok = torch.arange(n, device=x.device).repeat_interleave(k)
        flat_w = weights.reshape(-1)
        flat_valid = valid.repeat_interleave(k) if valid is not None else None
        if flat_valid is not None:
            # Masked dispatch: pads take no slot at all, so the first-come rank
            # counts valid assignments only (identical to the legacy rank when
            # every position is valid).
            counts = F.one_hot(flat_e, e) * flat_valid.unsqueeze(1)
            pos = (counts.cumsum(0) - 1).gather(1, flat_e.unsqueeze(1)).squeeze(1)
        else:
            pos = _expert_positions(flat_e, e, static=self.dispatch_mode == "static")
        if self.dispatch_mode == "static":
            # Keep all shapes fixed: overflow assignments share one discarded row.
            # Grouping preserves the legacy token-major, first-come order.
            keep = pos < capacity
            if flat_valid is not None:
                keep = keep & flat_valid
            dummy = e * capacity
            slot = torch.where(keep, flat_e * capacity + pos, dummy)
            buf = x.new_zeros(e * capacity + 1, d)
            buf = torch.index_add(buf, 0, slot, x[flat_tok] * keep.unsqueeze(1).to(x.dtype))
            expert_buf = buf[:e * capacity]
        else:
            keep = pos < capacity
            if flat_valid is not None:
                keep = keep & flat_valid
            slot = flat_e * capacity + pos
            buf = x.new_zeros(e * capacity, d)
            buf[slot[keep]] = x[flat_tok[keep]]
            expert_buf = buf
        shared_linear = getattr(self, "_shared_c_expert_linear", None)
        if shared_linear is not None:
            if not qat:
                raise ValueError("shared-C QAT context requires qat=True")
            expert_input = expert_buf.view(e, capacity, d)
            h = shared_linear(expert_input, self.w_gate_up)
            g, u = h.split(self.hidden, dim=-1)
            activation = getattr(self, "_shared_c_swiglu", None)
            mixed = activation(g, u) if activation is not None else F.silu(g) * u
            out = shared_linear(mixed, self.w_down).view(e * capacity, d)
        else:
            cache = getattr(self, "_step_cache", None)
            if cache is not None and "w_gu" in cache:
                w_gu, w_dn = cache["w_gu"], cache["w_dn"]
            else:
                fq = getattr(self, "_opt_fq_stacked", _fq_stacked)
                if (getattr(self, "qat_scale", "fp32") == "q15"
                        and getattr(self, "_opt_fq_stacked_scale", None) != "q15"):
                    fq = lambda w: _fq_stacked(w, self._qat_quantize)
                w_gu = fq(self.w_gate_up) if qat else self.w_gate_up
                w_dn = fq(self.w_down) if qat else self.w_down
                if cache is not None:
                    cache["w_gu"], cache["w_dn"] = w_gu, w_dn
            h = torch.bmm(expert_buf.view(e, capacity, d), w_gu.to(buf.dtype))
            g, u = h.split(self.hidden, dim=-1)
            out = torch.bmm(F.silu(g) * u, w_dn.to(buf.dtype)).view(e * capacity, d)
        if self.dispatch_mode == "static":
            out = torch.cat((out, out.new_zeros(1, d)), dim=0)

        y = x.new_zeros(n, d)
        if self.dispatch_mode == "static":
            contrib = out[slot] * flat_w.unsqueeze(1).to(out.dtype)
            contrib = contrib * keep.unsqueeze(1).to(contrib.dtype)
            y = torch.index_add(y, 0, flat_tok, contrib.to(y.dtype))
        else:
            contrib = out[slot[keep]] * flat_w[keep].unsqueeze(1).to(out.dtype)
            y.index_add_(0, flat_tok[keep], contrib.to(y.dtype))
        if collect_stats:
            dropped = (1.0 - keep[flat_valid].float().mean() if flat_valid is not None
                       else 1.0 - keep.float().mean())
        else:
            dropped = None
        return y, dropped


class HashedEngram(nn.Module):
    """Two hashed n-gram tables (MicroSD-resident) + resident gated projection."""

    def __init__(self, cfg: T64CSConfig):
        super().__init__()
        self.num_slots = cfg.engram_slots
        self.sentinel = cfg.vocab_size
        self.bigram = nn.Embedding(cfg.engram_slots, cfg.engram_dim)
        self.trigram = nn.Embedding(cfg.engram_slots, cfg.engram_dim)
        mem_dim = 2 * cfg.engram_dim
        self.mem_norm = RMSNorm(mem_dim, eps=cfg.rms_norm_eps)
        self.k_proj = nn.Linear(mem_dim, cfg.d_model, bias=False)
        self.v_proj = nn.Linear(mem_dim, cfg.d_model, bias=False)
        self.h_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.k_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.scale = 1.0 / math.sqrt(cfg.d_model)

    def forward(
        self,
        x: torch.Tensor,
        input_ids: torch.Tensor,
        left_ctx: Optional[torch.Tensor],
        qat: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        s2, s3 = ngram_slot_ids(input_ids, self.num_slots, self.sentinel, left_ctx)
        mem = self.mem_norm(torch.cat([self.bigram(s2), self.trigram(s3)], dim=-1))
        q = qat_quantizer(self, fake_quantize_tile_int4) if qat else (lambda w: w)
        k = F.linear(mem, q(self.k_proj.weight))
        v = F.linear(mem, q(self.v_proj.weight))
        gate = torch.sigmoid((self.h_norm(x) * self.k_norm(k)).sum(-1, keepdim=True) * self.scale)
        return x + gate * v, gate.mean()


def attention(attn: T64Q1Attention, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, qat: bool,
              kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
              gate: Optional[nn.Linear] = None,
              mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """GQA attention with T64Q1Attention weights; optionally attend over externally supplied (roped) K/V and scale each
    query head's output by sigmoid(gate(x)) before o_proj. mask: optional (b, 1, s, s) bool, True = may attend
    (document mask and/or sliding window, see attn_mask_for); None = plain causal."""
    fast = getattr(attn, "_opt_attention", None)
    if fast is not None:
        return fast(attn, x, cos, sin, qat, kv, gate) if mask is None else fast(attn, x, cos, sin, qat, kv, gate, mask)
    b, s, _ = x.shape
    q_fn = qat_quantizer(attn, fake_quantize_tile_int4) if qat else (lambda w: w)
    qq = qat_quantizer(attn.q_proj, q_fn) if qat else q_fn
    qk = qat_quantizer(attn.k_proj, q_fn) if qat else q_fn
    qv = qat_quantizer(attn.v_proj, q_fn) if qat else q_fn
    qo = qat_quantizer(attn.o_proj, q_fn) if qat else q_fn
    q = F.linear(x, qq(attn.q_proj.weight)).view(b, s, attn.n_heads, attn.head_dim).transpose(1, 2)
    if kv is None:
        k = F.linear(x, qk(attn.k_proj.weight)).view(b, s, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
        v = F.linear(x, qv(attn.v_proj.weight)).view(b, s, attn.n_kv_heads, attn.head_dim).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
    else:
        k, v = kv
        q, _ = apply_rotary_pos_emb(q, q[:, :1], cos, sin)
    rep = attn.num_kv_groups
    if mask is None:
        out = F.scaled_dot_product_attention(q, k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1), is_causal=True)
    else:
        out = F.scaled_dot_product_attention(q, k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1), attn_mask=mask)
    if gate is not None:
        out = out * torch.sigmoid(gate(x)).transpose(1, 2).unsqueeze(-1)
    out = F.linear(out.transpose(1, 2).contiguous().view(b, s, -1), qo(attn.o_proj.weight))
    return out, (k, v)


def attn_mask_for(input_ids: torch.Tensor, doc_bos: Optional[int], window: int) -> Optional[torch.Tensor]:
    """Boolean (b, 1, s, s) attention mask, True = may attend. Always causal. If doc_bos is set, a query may only see
    keys in its own document (a document starts at each doc_bos token; tokens before the first BOS in the window form
    one document). If window > 0, a query sees at most the last `window` keys including itself (console KV length).
    Returns None when neither applies, so callers keep the fast is_causal path."""
    if doc_bos is None and window <= 0:
        return None
    s = input_ids.shape[1]
    i = torch.arange(s, device=input_ids.device)
    m = (i[None, :] <= i[:, None])
    if window > 0:
        m = m & (i[:, None] - i[None, :] < window)
    m = m[None]
    if doc_bos is not None:
        doc = torch.cumsum((input_ids == doc_bos).to(torch.int32), dim=1)
        m = m & (doc[:, :, None] == doc[:, None, :])
    return m[:, None]


class CoreBlock(nn.Module):
    def __init__(self, cfg: T64CSConfig):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.attn = T64Q1Attention(cfg.attention_config())
        self.ffn_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        self.shared_ffn = SwiGLU(cfg.d_model, cfg.shared_ffn_hidden)
        self.experts = StreamedExpertPool(cfg.d_model, cfg.expert_ffn_hidden, cfg.num_experts) if cfg.use_moe else None
        if cfg.attn_headwise_gate:
            self.attn_gate = nn.Linear(cfg.d_model, cfg.n_heads, bias=False)


class T64CSHybrid(nn.Module):
    arch_name = "t64cs_hybrid"

    def __init__(self, cfg: T64CSConfig):
        super().__init__()
        assert cfg.route_mode in ("per_step", "per_layer")
        self.cfg = cfg
        if cfg.mask_padding_in_routing and (type(cfg.routing_pad_id) is not int
                                            or not 0 <= cfg.routing_pad_id < cfg.vocab_size):
            raise ValueError("routing_pad_id must be an in-vocabulary token ID")
        if cfg.head_tied_input and cfg.head_rank is None:
            raise ValueError("head_tied_input requires head_rank")
        self.embedding = None if cfg.head_tied_input else nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.rope = RotaryEmbedding(cfg.head_dim, max_seq_len=cfg.max_seq_len, base=cfg.rope_base)
        self.blocks = nn.ModuleList([CoreBlock(cfg) for _ in range(cfg.n_groups * cfg.n_physical_layers)])
        self.step_embed = nn.Embedding(cfg.n_steps, cfg.d_model)
        self.routers = nn.ModuleList([nn.Linear(cfg.d_model, cfg.num_experts, bias=False) for _ in range(cfg.n_routers)]) if cfg.use_moe else None
        mla.validate_cfg(cfg)
        self.lookahead = mla.LookaheadRouting(cfg) if cfg.moe_route_source != "current" else None
        self.moe_telemetry: Dict[str, object] = {}
        self.moe_pass_telemetry: Dict[str, object] = {}
        self.expert_cos_every = 10   # stats_for_log calls between expert-cosine reads (0 = off); only used with moe_telemetry
        self._stats_calls = 0
        self.engram = HashedEngram(cfg) if cfg.use_engram else None
        if cfg.engram_v2 is not None:
            from experiments.t64_quality.engram_v2 import EngramV2
            assert not cfg.use_engram, "engram_v2 replaces the legacy engram; set use_engram=False"
            self.engram = EngramV2(cfg.d_model, cfg.vocab_size, cfg.engram_v2, cfg.rms_norm_eps)
        self.loop_gate = nn.Parameter(torch.zeros(sum(cfg.group_loop_counts))) if cfg.loop_inject else None
        self.final_norm = RMSNorm(cfg.d_model, eps=cfg.rms_norm_eps)
        if cfg.head_rank is not None:
            if not isinstance(cfg.head_rank, int) or isinstance(cfg.head_rank, bool) or cfg.head_rank < 1:
                raise ValueError("head_rank must be a positive int or None")
            self.head_a = nn.Parameter(torch.empty(cfg.d_model, cfg.head_rank))
            self.head_b = nn.Parameter(torch.empty(cfg.head_rank, cfg.vocab_size))
        self.qat_enabled = False
        self.device_telemetry = False
        self.compile_block = False
        self.collect_stats = True  # trainer may disable on non-logging micro-batches (avoids host syncs); stats-only
        self.moe_telemetry_log_only = False
        self.s2_no_sync = False
        self.moe_dispatch = "legacy"
        # Evaluation-only ablations. These are plain attributes, not checkpoint
        # parameters, so the saved model shape and the default forward stay fixed.
        self.engram_muted = False
        self.eval_head_fp16 = False
        self._eval_head_fp16_weights = None
        self.active_loops = cfg.loops  # inference-time depth (elastic models may run fewer or equal loops)
        self.last_stats: Dict[str, float] = {}
        self.moe_sticky_aux_weight = 0.0  # training-only; absent from checkpoint/config ABI
        self.measure_moe_reuse = False
        self._init_weights()
        if cfg.engram_v2 is not None:
            self.engram.reset_parameters()  # zero-init value projection must survive the generic init

    def _init_weights(self) -> None:
        proj_std = 0.02 / math.sqrt(2 * self.cfg.n_steps)
        for name, p in self.named_parameters():
            if p.dim() < 2:
                continue
            if any(t in name for t in ("embedding", "step_embed", "bigram", "trigram", "routers")):
                nn.init.normal_(p, mean=0.0, std=0.02)
            elif "o_proj" in name or "down" in name or "v_proj" in name and "engram" in name:
                nn.init.normal_(p, mean=0.0, std=proj_std)
            else:
                nn.init.normal_(p, mean=0.0, std=0.02)

    def enable_qat(self, enabled: bool = True) -> None:
        self.qat_enabled = enabled

    def set_qat_scale(self, mode: str) -> None:
        set_qat_scale(self, mode)

    def _input_embedding(self, input_ids: torch.Tensor, qat: bool):
        q_fn = qat_quantizer(self, fake_quantize_tile_int4)
        if self.cfg.head_tied_input:
            # Keep canonical A[d,r], B[r,V]; quantization follows the existing
            # deployed output orientations (A^T[r,d], B^T[V,r]).
            ha, hb = self.head_a, self.head_b
            if qat:
                ha = q_fn(ha.t()).t()
                hb = q_fn(hb.t()).t()
            return F.embedding(input_ids, hb.t()) @ ha.t(), None, (ha, hb)
        emb_w = q_fn(self.embedding.weight) if qat else self.embedding.weight
        return F.embedding(input_ids, emb_w), emb_w, None

    def set_eval_head_fp16(self, enabled: bool = True) -> None:
        """Use an FP16 output-head copy during eval while keeping QAT input embeddings."""
        enabled = bool(enabled)
        if enabled and self.training:
            raise RuntimeError("FP16 output-head override is evaluation-only")
        self.eval_head_fp16 = enabled
        if not enabled:
            self._eval_head_fp16_weights = None
        elif self.cfg.head_rank is None:
            self._eval_head_fp16_weights = (self.embedding.weight.detach().to(dtype=torch.float16),)
        else:
            self._eval_head_fp16_weights = (
                self.head_a.detach().to(dtype=torch.float16),
                self.head_b.detach().to(dtype=torch.float16),
            )

    def _route(self, router: int | torch.Tensor, h: torch.Tensor, collect_stats: bool = True,
               valid: Optional[torch.Tensor] = None, *, sticky=None
               ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        with no_autocast(h.device):
            # Compiled blocks pass the weight to avoid guarding a Python layer index.
            # Preserve integer access for decoders and custom eager routing subclasses.
            weight = router if isinstance(router, torch.Tensor) and router.ndim == 2 else self.routers[router].weight
            shared_router = getattr(self, "_shared_c_router", None)
            if shared_router is None:
                logits = F.linear(h.float(), weight.float())
                probs = logits.softmax(-1)
            else:
                logits, probs = shared_router(h.float(), weight.float())
        if shared_router is None:
            w, idx = probs.topk(self.cfg.top_k, dim=-1)
        else:
            idx = logits.argmax(dim=-1, keepdim=True)
            w = probs.gather(-1, idx)
        if sticky is not None:
            pairs, losses, overlaps = sticky
            shape = (*pairs.shape[:1], pairs.shape[1] + 1, -1)
            loss, overlap = mla.sticky_routing(probs.reshape(shape), idx.reshape(shape), pairs)
            losses.append(loss)
            overlaps.append(overlap)
        if valid is not None:
            ptop = w.detach().float()[valid].mean() if collect_stats else None
        else:
            ptop = w.detach().float().mean() if collect_stats else None
        if self.cfg.top_k > 1 or not self.cfg.moe_top1_raw_gate:
            w = w / w.sum(-1, keepdim=True).clamp_min(1e-9)
        elif self.cfg.moe_top1_st_gate:
            w = w / w.detach().clamp_min(1e-9)
        e = self.cfg.num_experts
        if valid is not None:
            nv = valid.sum().clamp_min(1).to(dtype=torch.float32)
            frac = F.one_hot(idx, e)[valid].sum(0).float() / (nv * self.cfg.top_k)
            balance = e * (frac * probs[valid].mean(0)).sum()
            z = torch.logsumexp(logits, dim=-1)[valid].pow(2).mean()
        else:
            frac = F.one_hot(idx, e).sum(1).float().mean(0) / self.cfg.top_k
            balance = e * (frac * probs.mean(0)).sum()
            z = torch.logsumexp(logits, dim=-1).pow(2).mean()
        return idx, w, balance, z, ptop

    def _loops(self) -> int:
        cfg = self.cfg
        if self.training and cfg.loops_train_range is not None:
            lo, hi = cfg.loops_train_range
            if not 1 <= lo <= hi <= cfg.loops or cfg.loops_train_dist not in ("uniform", "geometric"):
                raise ValueError("loops_train_range needs 1 <= lo <= hi <= loops and dist uniform|geometric")
            if cfg.loops_train_dist == "uniform":
                return random.randint(lo, hi)
            k = lo
            while k < hi and random.random() < 0.5:
                k += 1
            return k
        if self.training and cfg.train_loops_min > 0:
            if cfg.train_loops_mean > 0:
                # Sampling is host RNG work; do not create a device scalar only to
                # synchronize it back to Python inside a compiled forward.
                mean = cfg.train_loops_mean
                limit = math.exp(-mean)
                product, k = 1.0, 0
                while product > limit:
                    k += 1
                    product *= random.random()
                k -= 1
                return max(cfg.train_loops_min, min(cfg.loops, k))
            return random.randint(cfg.train_loops_min, cfg.loops)
        return self.active_loops

    def forward(
        self,
        input_ids: torch.Tensor,
        left_ctx: Optional[torch.Tensor] = None,
        return_head_features: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return qat_forward(self, self._forward_qat, input_ids, left_ctx, return_head_features)

    def _forward_qat(self, input_ids, left_ctx=None, return_head_features=False):
        if self.lookahead is None:
            ctx0 = mla.RouteCtx() if (self.cfg.use_moe and self.cfg.moe_telemetry) else None
            result = self._forward_impl(input_ids, left_ctx, ctx0, return_head_features=return_head_features)
            return result[:3] if return_head_features else result[:2]
        cfg = self.cfg
        b, s = input_ids.shape
        ctx = mla.RouteCtx()
        if cfg.moe_route_source == "prev_token":
            h_prev = None  # pass 0: learned default route everywhere
            for j in range(cfg.moe_prev_passes - 1):
                ctx = mla.RouteCtx()
                ctx.prev_h = self.lookahead.shifted(h_prev, b, s)
                if cfg.moe_route_detach:
                    with torch.no_grad():
                        prior = self._forward_impl(input_ids, left_ctx, ctx, return_head_features=return_head_features)
                        h_prev = prior[0] if return_head_features else prior[2]
                else:
                    prior = self._forward_impl(input_ids, left_ctx, ctx, return_head_features=return_head_features)
                    h_prev = prior[0] if return_head_features else prior[2]
            ctx = mla.RouteCtx()
            ctx.prev_h = self.lookahead.shifted(h_prev.detach() if cfg.moe_route_detach else h_prev, b, s)
        result = self._forward_impl(input_ids, left_ctx, ctx, return_head_features=return_head_features)
        return result[:3] if return_head_features else result[:2]

    def _dense_block(self, blk, x, step_w, cos, sin, qat, shared_kv, mask=None):
        x = x + step_w
        a, kv = attention(blk.attn, blk.attn_norm(x), cos, sin, qat, shared_kv, getattr(blk, "attn_gate", None), mask)
        x = x + a
        x = x + blk.shared_ffn(blk.ffn_norm(x), qat=qat)
        return x, kv

    def enable_compile_block(self) -> None:
        self.compile_block = True
        self._block_c = torch.compile(self._dense_block)

    def _forward_impl(
        self,
        input_ids: torch.Tensor,
        left_ctx: Optional[torch.Tensor],
        rctx: Optional["mla.RouteCtx"],
        return_head_features: bool = False,
    ):
        cfg = self.cfg
        la = self.lookahead
        b, s = input_ids.shape
        qat = self.qat_enabled
        q_fn = qat_quantizer(self, fake_quantize_tile_int4)
        x, emb_w, tied_head_weights = self._input_embedding(input_ids, qat)
        e0 = x
        cos, sin = self.rope(s, input_ids.device)
        # Runtime-only training options (not in arch_config): document mask and sliding attention window.
        amask = attn_mask_for(input_ids, getattr(self, "attn_doc_bos", None), getattr(self, "attn_window", 0))
        if self.engram is not None:
            # The document mask must also cut Engram n-gram history at BOS, or packed documents leak in.
            if getattr(self, "attn_doc_bos", None) is not None and isinstance(self.engram, HashedEngram):
                raise NotImplementedError("attn_doc_bos with legacy HashedEngram: use Engram V2")
            self.engram.doc_bos = getattr(self, "engram_doc_bos", getattr(self, "attn_doc_bos", None))

        aux = x.new_zeros((), dtype=torch.float32)
        n = b * s
        valid = input_ids.reshape(n) != cfg.routing_pad_id if cfg.mask_padding_in_routing else None
        # Routing capacity uses the static token extent. Using valid.sum() here
        # introduced a device-to-host synchronization and Dynamo graph break.
        n_route = n
        # Flag off passes no extra kwarg: call signatures stay byte-identical to legacy
        # (monkeypatch wrappers that forward fixed signatures keep working).
        extra = {"valid": valid} if valid is not None else {}
        route_extra = extra
        sticky_losses, sticky_overlaps = [], []
        if cfg.use_moe and (self.moe_sticky_aux_weight or self.measure_moe_reuse):
            pairs = torch.ones_like(input_ids[:, 1:], dtype=torch.bool)
            if valid is not None:
                valid2d = valid.view(b, s)
                pairs = pairs & valid2d[:, :-1] & valid2d[:, 1:]
            bos = getattr(self, "engram_doc_bos", getattr(self, "attn_doc_bos", None))
            if bos is not None:
                pairs = pairs & (input_ids[:, 1:] != bos)
            route_extra = {**extra, "sticky": (pairs, sticky_losses, sticky_overlaps)}
        capacity = max(1, math.ceil(cfg.capacity_factor * n_route * cfg.top_k / cfg.num_experts)) if self.training else n
        stats_enabled = not self.s2_no_sync or self.collect_stats
        drops, balances, zs, reuse, ptops, rmss = [], [], [], [], [], []
        gate_mean = None
        loops = self._loops()
        P = cfg.n_physical_layers
        t = 0  # executed-step counter (engram injection point)
        group_step_base = 0
        group_gate_base = 0
        group_counts = cfg.group_loop_counts
        resident_group_hook = getattr(self, "_resident_group_hook", None)

        for g in range(cfg.n_groups):
            prev_idx: Dict[int, torch.Tensor] = {}
            tied: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
            kv_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
            for r in range(min(loops, group_counts[g])):
                if self.loop_gate is not None and r > 0:
                    x = x + self.loop_gate[group_gate_base + r] * e0
                for layer in range(P):
                    step = group_step_base + r * P + layer
                    blk = self.blocks[g * P + layer]
                    if self.compile_block and not cfg.use_moe and la is None:
                        shared_kv = kv_cache.get(layer) if cfg.kv_share_loops and r > 0 else None
                        x, kv = self._block_c(blk, x, self.step_embed.weight[step], cos, sin, qat, shared_kv, amask)
                        if cfg.kv_share_loops and r == 0:
                            kv_cache[layer] = kv
                        if self.engram is not None and not self.engram_muted and t == cfg.engram_after_step:
                            x, gate_mean = self.engram(x, input_ids, left_ctx, qat=qat)
                        t += 1
                        continue
                    x = x + self.step_embed.weight[step]
                    h_attn = blk.attn_norm(x)
                    deferred = False
                    if cfg.use_moe:
                        if cfg.route_mode == "per_step" or r == 0:
                            ridx = step if cfg.route_mode == "per_step" else g * P + layer
                            router = self.routers[ridx].weight if torch.compiler.is_compiling() else ridx
                            if la is None:
                                idx, w, balance, z, pt = self._route(router, h_attn.reshape(n, -1), collect_stats=stats_enabled, **route_extra)
                            elif la.mode == "prev_token":
                                idx, w, balance, z, pt = self._route(router, rctx.prev_h, collect_stats=stats_enabled, **route_extra)
                            elif rctx.source is not None:
                                idx, w, balance, z, pt = self._route(router, rctx.source, collect_stats=stats_enabled, **route_extra)
                            else:  # early_layer, step 0: route after the first resident pass below
                                deferred = True
                            if not deferred:
                                balances.append(balance)
                                if stats_enabled and pt is not None:
                                    ptops.append(pt)
                                zs.append(z)
                                tied[layer] = (idx, w)
                            if not deferred:
                                with torch.no_grad():
                                    if stats_enabled and layer in prev_idx:
                                        reuse.append((idx.unsqueeze(-1) == prev_idx[layer].unsqueeze(-2)).any(-1).float().mean())
                                    if stats_enabled:
                                        prev_idx[layer] = idx
                        else:
                            idx, w = tied[layer]
                    shared_kv = kv_cache.get(layer) if cfg.kv_share_loops and r > 0 else None
                    a, kv = attention(blk.attn, h_attn, cos, sin, qat, shared_kv, getattr(blk, "attn_gate", None), amask)
                    if cfg.kv_share_loops and r == 0:
                        kv_cache[layer] = kv
                    x = x + a
                    h = blk.ffn_norm(x)
                    ffn = blk.shared_ffn(h, qat=qat)
                    if deferred:
                        la.set_source(rctx, x + ffn)
                        ridx = step if cfg.route_mode == "per_step" else g * P + layer
                        router = self.routers[ridx].weight if torch.compiler.is_compiling() else ridx
                        idx, w, balance, z, pt = self._route(router, rctx.source, collect_stats=stats_enabled, **route_extra)
                        balances.append(balance)
                        if stats_enabled and pt is not None:
                            ptops.append(pt)
                        zs.append(z)
                        tied[layer] = (idx, w)
                        with torch.no_grad():
                            if stats_enabled:
                                prev_idx[layer] = idx
                    if (cfg.use_moe and cfg.moe_telemetry and rctx is not None
                            and (not (self.moe_telemetry_log_only or self.s2_no_sync) or self.collect_stats)):
                        rctx.tele_passes.append((f"g{g}_l{layer}_p{r}", idx.detach(), w.detach()))
                        if cfg.route_mode == "per_step" or r == 0:
                            rctx.tele.append(idx.detach())
                    if cfg.use_moe:
                        routed, dropped = blk.experts(h.reshape(n, -1), idx, w, capacity, qat=qat, collect_stats=stats_enabled, **extra)
                        ffn = ffn + routed.view(b, s, -1)
                        if stats_enabled and dropped is not None:
                            drops.append(dropped)
                        if stats_enabled:
                            rmss.append(routed.detach().float().pow(2).mean().sqrt())
                    x = x + ffn
                    if self.engram is not None and not self.engram_muted and t == cfg.engram_after_step:
                        x, gate_mean = self.engram(x, input_ids, left_ctx, qat=qat)
                    t += 1
            group_step_base += group_counts[g] * P
            group_gate_base += group_counts[g]
            if resident_group_hook is not None:
                # Experiment-only hook at the full group boundary, after
                # all repeats/KV updates and before the next step embedding.
                x = resident_group_hook(g, x)

        x = self.final_norm(x)
        h_final = x
        if return_head_features:
            if self.eval_head_fp16:
                raise RuntimeError("head features are available only for the training output head")
            if cfg.head_rank is None:
                head_weights = (emb_w,)
            else:
                ha, hb = tied_head_weights or (self.head_a, self.head_b)
                if qat and tied_head_weights is None:
                    ha = q_fn(ha.t()).t()
                    hb = q_fn(hb.t()).t()
                head_weights = (ha, hb)
            logits = h_final
        elif cfg.head_rank is None:
            if self.eval_head_fp16:
                if self.training or self._eval_head_fp16_weights is None:
                    raise RuntimeError("FP16 output-head override was not configured for eval")
                (head_w,) = self._eval_head_fp16_weights
                logits = F.linear(x.to(dtype=torch.float16), head_w).to(dtype=x.dtype)
            else:
                logits = F.linear(x, emb_w)
        else:
            # Tiles are taken in deployed (out, in) orientation: A^T is (r, d), B^T is (V, r).
            ha, hb = tied_head_weights or (self.head_a, self.head_b)
            if self.eval_head_fp16:
                if self.training or self._eval_head_fp16_weights is None:
                    raise RuntimeError("FP16 output-head override was not configured for eval")
                ha, hb = self._eval_head_fp16_weights
                x = x.to(dtype=torch.float16)
                logits = F.linear(F.linear(x, ha.t()), hb.t()).to(dtype=h_final.dtype)
            else:
                shared_head = getattr(self, "_shared_c_head_linear", None)
                if shared_head is not None:
                    if not qat or tied_head_weights is not None:
                        raise ValueError("shared-C head requires QAT and untied head weights")
                    logits = shared_head(shared_head(x, ha.t()), hb.t())
                else:
                    if qat and tied_head_weights is None:
                        ha = q_fn(ha.t()).t()
                        hb = q_fn(hb.t()).t()
                    logits = F.linear(F.linear(x, ha.t()), hb.t())

        if stats_enabled:
            self.last_stats = {"loops": loops, "effective_steps_executed": t}
        if cfg.use_moe:
            balance = torch.stack(balances).mean()
            zloss = torch.stack(zs).mean()
            aux = balance + 0.1 * zloss
            if sticky_losses:
                if self.training:
                    aux = aux + self.moe_sticky_aux_weight * torch.stack(sticky_losses).mean()
                self.last_stats.update(
                    router_sticky_loss=torch.stack(sticky_losses).mean().detach(),
                    router_adjacent_reuse=torch.stack(sticky_overlaps).mean(),
                )
            if self.collect_stats:
                self.last_stats.update({
                    "router_balance": balance.detach(),
                    "router_z": zloss.detach(),
                    "expert_drop_frac": torch.stack(drops).mean().detach() if drops else 0.0,
                    "loop_expert_reuse": torch.stack(reuse).mean() if reuse else 1.0,
                    "moe_ptop_mean": torch.stack(ptops).mean().detach() if ptops else 0.0,
                    "moe_expert_out_rms": torch.stack(rmss).mean().detach() if rmss else 0.0,
                })
        if gate_mean is not None and self.collect_stats:
            if not getattr(self.engram, "device_telemetry", False):
                # Read-only exposure of the deferred window counters; the log read (read_device_stats())
                # resets them afterwards. Only reached on the last micro-batch of a log step.
                if hasattr(self.engram, "read_device_stats"):
                    self.last_stats.update(self.engram.read_device_stats(reset=False))
                self.last_stats["engram_gate_mean"] = gate_mean.detach()
        if (cfg.use_moe and cfg.moe_telemetry and rctx is not None
                and (not (self.moe_telemetry_log_only or self.s2_no_sync) or self.collect_stats)):
            self._record_moe_telemetry(rctx, b, s)
        return (h_final, aux, head_weights) if return_head_features else (logits, aux, h_final)

    def _record_moe_telemetry(self, rctx, b: int, s: int) -> None:
        cfg = self.cfg
        tel = mla.route_telemetry(rctx.tele, b, s, cfg.num_experts, cfg.top_k, cfg.capacity_factor,
                                  _int4_bytes(3 * cfg.d_model * cfg.expert_ffn_hidden))
        self.moe_telemetry = tel
        self.moe_pass_telemetry = mla.expert_pass_telemetry(rctx.tele_passes, cfg.num_experts, cfg.top_k)
        self.last_stats.update({
            "moe_entropy_mean": tel["entropy_mean"], "moe_entropy_min": tel["entropy_min"],
            "moe_overflow_mean": tel["overflow_mean"], "moe_consec_reuse": tel["consecutive_reuse_mean"],
            "moe_bytes_tok_cache0": tel["bytes_per_token_cache0"],
            "moe_bytes_tok_cache1": tel["bytes_per_token_cache1"],
            "moe_bytes_tok_cache2": tel["bytes_per_token_cache2"],
            "moe_expert_pass_count": float(self.moe_pass_telemetry["passes"]),
        })

    @torch.no_grad()
    def expert_cosine_mean(self) -> float:
        """Mean pairwise (uncentred) cosine of the flattened w_gate_up across the experts of each block; copies read ~1.0."""
        vals = []
        for blk in self.blocks:
            if blk.experts is None:
                continue
            w = blk.experts.w_gate_up.detach().float().flatten(1)
            w = torch.nn.functional.normalize(w, dim=1)
            e = w.shape[0]
            c = (w @ w.T).sum() - e
            vals.append(c / (e * (e - 1)))
        return float(torch.stack(vals).mean()) if vals else 0.0

    def stats_for_log(self) -> Dict[str, float]:
        """Return Python scalars for the trainer log, reading device telemetry once."""
        stats = {k: (float(v.detach().cpu()) if isinstance(v, torch.Tensor) else v)
                 for k, v in self.last_stats.items()}
        if (self.cfg.use_moe and self.cfg.moe_telemetry and self.expert_cos_every
                and self._stats_calls % self.expert_cos_every == 0
                and (not (self.moe_telemetry_log_only or self.s2_no_sync) or self.collect_stats)):
            stats["moe_expert_cos_mean"] = self.expert_cosine_mean()
        if self.moe_pass_telemetry:
            pt = self.moe_pass_telemetry
            stats["moe_expert_counts"] = {lab: [int(x) for x in c.tolist()] for lab, c in pt["counts_per_pass"]}
            stats["moe_expert_mass"] = {lab: [round(float(x), 6) for x in m.tolist()]
                                        for lab, m in pt["mass_per_pass"]}
            stats["moe_dead_expert_frac"] = {lab: round(float(d), 6) for lab, d in pt["dead_frac_per_pass"]}
            stats["moe_dead_expert_frac_window"] = float(pt["dead_frac_window"])
        self._stats_calls += 1
        if self.engram is not None and hasattr(self.engram, "read_device_stats"):
            engram_stats = self.engram.read_device_stats()
            stats.update(engram_stats)
            if "engram_v2_gate_mean" in stats:
                stats["engram_gate_mean"] = stats["engram_v2_gate_mean"]
        return stats


def build_model(cfg_dict: Optional[Dict[str, Any]] = None) -> T64CSHybrid:
    return T64CSHybrid(T64CSConfig(**(cfg_dict or {})))


def _int4_bytes(params: int) -> int:
    # 4-bit codes + one fp16 scale per 8x64 tile (matches fake_quantize_tile_int4)
    return params // 2 + 2 * math.ceil(params / 512)


def footprint_report(cfg: T64CSConfig, target_tok_s: float = 1.5, ctx: int = 256) -> Dict[str, Any]:
    """Parameter / byte / MAC budget for RDRAM residency, PI streaming, RSP compute and MicroSD.

    Timing estimates use physical constants (PI pipeline 11.7 MB/s, PI peak 13.99 MB/s, RSP INT4 GEMV
    0.355 ticks/MAC) and the current-kernel CPU overhead of ~40 ms per effective layer; they are
    estimates, not console measurements of this architecture.
    """
    d = cfg.d_model
    G, P, L = cfg.n_groups, cfg.n_physical_layers, cfg.loops
    counts = cfg.group_loop_counts
    attn_q_o = 2 * d * cfg.n_heads * cfg.head_dim
    attn_kv = 2 * d * cfg.n_kv_heads * cfg.head_dim
    attn = attn_q_o + attn_kv
    shared = 3 * d * cfg.shared_ffn_hidden
    expert = 3 * d * cfg.expert_ffn_hidden
    router = d * cfg.num_experts if cfg.use_moe else 0
    embed = 0 if cfg.head_tied_input else cfg.vocab_size * d
    eng_proj = 2 * (2 * cfg.engram_dim) * d if cfg.use_engram else 0
    n_pool = G * P * cfg.num_experts if cfg.use_moe else 0
    steps = cfg.n_steps

    group_core = P * (attn + shared)
    resident_core = (G * group_core if cfg.core_resident else 0) + eng_proj
    attn_gate = d * cfg.n_heads if cfg.attn_headwise_gate else 0  # FP16 head-wise gate per physical block
    resident_bytes = _int4_bytes(resident_core) + 2 * (cfg.n_routers * router + steps * d + 4 * d * G * P + G * P * attn_gate)
    expert_bytes = _int4_bytes(expert)
    routed_steps = (steps if cfg.route_mode == "per_step" else G * P) if cfg.use_moe else 0
    loads_per_token = routed_steps * cfg.top_k
    head_bytes = _int4_bytes(embed) if cfg.head_rank is None else _int4_bytes(cfg.head_rank * (d + cfg.vocab_size))
    core_stream = 0 if cfg.core_resident else G * _int4_bytes(group_core)
    streamed = loads_per_token * expert_bytes + head_bytes + core_stream
    kv_layers = G * P if cfg.kv_share_loops else steps
    kv_per_token = kv_layers * cfg.n_kv_heads * cfg.head_dim * 2  # INT8 K and V
    sd_slot_bytes = cfg.engram_dim * 2
    budget_bytes = PI_BYTES_PER_SEC / target_tok_s

    kv_proj_steps = kv_layers
    head_macs = embed if cfg.head_rank is None else cfg.head_rank * (d + cfg.vocab_size)
    macs = (head_macs + eng_proj + steps * (attn_q_o + attn_gate + shared + (cfg.top_k * expert if cfg.use_moe else 0))
            + kv_proj_steps * attn_kv + steps * 2 * cfg.n_heads * cfg.head_dim * ctx)
    pi_ms = 1000.0 * streamed / PI_BYTES_PER_SEC_PIPELINE
    rsp_ms = 1000.0 * macs * RSP_TICKS_PER_MAC_INT4 / COUNT_HZ
    cpu_ms = 1000.0 * steps * CPU_LAYER_OVERHEAD_SEC

    v2_rep = None
    if cfg.engram_v2 is not None:
        from experiments.t64_quality.engram_v2 import byte_report
        v2_rep = byte_report(cfg.engram_v2, d_model=d, vocab_size=cfg.vocab_size)

    return {
        "config": asdict(cfg),
        "params": {
            "embedding_tied_head": embed,
            "factorized_head": 0 if cfg.head_rank is None else cfg.head_rank * (d + cfg.vocab_size),
            "resident_core": resident_core,
            "per_expert": expert,
            "expert_pool_total": n_pool * expert,
            "routers": cfg.n_routers * router,
            "engram_tables_sd": 2 * cfg.engram_slots * cfg.engram_dim if cfg.use_engram else (int(v2_rep["table_params"]) if v2_rep else 0),
            "effective_layers": steps,
        },
        "rdram": {
            "resident_weights_bytes": resident_bytes,
            # looped streamed groups must hold a whole group plus one prefetched layer; loops == 1 streams layer by layer
            "core_stream_double_buffer_bytes": 0 if cfg.core_resident else (
                _int4_bytes(group_core) + _int4_bytes(attn + shared)
                if max(counts) > 1 else 2 * _int4_bytes(attn + shared)),
            "kv_bytes_per_token_int8": kv_per_token,
            "kv_bytes_ctx256": 256 * kv_per_token,
            "kv_bytes_ctx1024": 1024 * kv_per_token,
            "expert_double_buffer_bytes": 2 * cfg.top_k * expert_bytes if cfg.use_moe else 0,
        },
        "pi_stream": {
            "expert_slab_bytes": expert_bytes,
            "slab_ge_16KiB": expert_bytes >= MIN_DMA_SLAB_BYTES,
            "expert_loads_per_token": loads_per_token,
            "head_bytes_per_token": head_bytes,
            "core_bytes_per_token": core_stream,
            "bytes_per_token": streamed,
            "pi_ms_per_token": 1000.0 * streamed / PI_BYTES_PER_SEC,
            "bus_bound_tok_s": PI_BYTES_PER_SEC / streamed,
            f"bus_duty_at_{target_tok_s}_tok_s": streamed / budget_bytes,
        },
        "compute": {
            "macs_per_token": macs,
            "ctx": ctx,
            "pi_ms_at_11p7MBps": pi_ms,
            "rsp_gemv_ms": rsp_ms,
            "cpu_overhead_ms_current_kernels": cpu_ms,
            "est_tok_s_ideal_overlap": 1000.0 / max(pi_ms, rsp_ms),
            "est_tok_s_current_kernels": 1000.0 / max(pi_ms, rsp_ms + cpu_ms),
        },
        "cart_sdram_bytes": n_pool * expert_bytes + head_bytes + resident_bytes + (core_stream if not cfg.core_resident else 0),
        "microsd": {
            "engram_bytes": 2 * cfg.engram_slots * sd_slot_bytes if cfg.use_engram else (int(v2_rep["table_bytes_deployed"]) if v2_rep else 0),
            "slot_bytes": sd_slot_bytes,
            "reads_per_token": 2 if cfg.use_engram else (int(v2_rep["lookups_per_token"]) if v2_rep else 0),
            "read_ms_per_token_uncontended": (2 if cfg.use_engram else (int(v2_rep["lookups_per_token"]) if v2_rep else 0)) * SD_SLOT_READ_SEC * 1000,
        },
        **({"engram_v2": v2_rep} if v2_rep is not None else {}),
    }


if __name__ == "__main__":
    import json

    print(json.dumps(footprint_report(T64CSConfig()), indent=2))
