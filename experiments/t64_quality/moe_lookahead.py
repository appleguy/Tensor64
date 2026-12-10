"""Prefetchable MoE routing for T64-CS Hybrid (new module; hooks live in t64cs_hybrid.py).

On N64 the experts stream over PI (~14 MB/s).  A router evaluated at the layer that consumes the
experts serialises the fetch behind compute.  Two route sources make the route known early while the
executed expert stays the TRUE selected one (predictions only prefetch; there is no misprediction):

  prev_token : routes for ALL MoE steps at token t come from per-step routers reading token t-1's final
               (post final_norm, pre-head) hidden state.  Lead time = one full token of compute.
               Position 0 of each row uses a learned default hidden vector.
  early_layer: routes for ALL MoE steps at token t come from the output of the first resident pass
               (attention + shared FFN of step 0) at token t (Pre-gated MoE style).  Lead time = the
               remaining compute after step 0 (step 0's own experts get no lead).
  prev_token_early: routers for ALL MoE steps at token t read token t-1's hidden state taken after the
               first resident pass (step-0 attention + shared FFN, before any MoE layer).  That state is
               route-independent, so training is ONE exact parallel pass (shift by one position; position 0
               uses the learned default) and ~one token of prefetch lead remains on N64.
  current    : existing behaviour (route at the consuming step).  No parameters added.

Training prev_token needs h_{t-1}, which itself depends on routes at t-1.  A single parallel pass cannot
produce that, so the model iterates (fixed-point / Jacobi): pass 0 routes position t from the learned
default, pass j routes from shift(H_{j-1}).  After j passes positions < j are exactly sequential-consistent;
`moe_prev_passes` >= seq_len reproduces token-by-token inference exactly (tested on a tiny model).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from experiments.t64_quality.model import RMSNorm

ROUTE_SOURCES = ("current", "prev_token", "early_layer", "prev_token_early")


def validate_cfg(cfg) -> None:
    if cfg.moe_route_source not in ROUTE_SOURCES:
        raise ValueError("moe_route_source must be one of %s" % (ROUTE_SOURCES,))
    if cfg.moe_route_source != "current" and not cfg.use_moe:
        raise ValueError("moe_route_source != 'current' requires use_moe")
    if cfg.moe_route_source == "prev_token" and cfg.moe_prev_passes < 2:
        raise ValueError("moe_prev_passes must be >= 2 for prev_token (pass 0 only has the default route)")


class RouteCtx:
    """Per-forward mutable routing state (not a module)."""

    def __init__(self) -> None:
        self.prev_h: Optional[torch.Tensor] = None   # (n, d) shifted hidden, prev_token
        self.source: Optional[torch.Tensor] = None   # (n, d) normed first-pass output, early_layer
        self.tele: List[torch.Tensor] = []           # per routed step: idx (n, k)
        self.tele_passes: List[tuple] = []           # per layer x pass: (label, idx, w)


class LookaheadRouting(nn.Module):
    """Parameters used only by non-default sources (never constructed for 'current')."""

    def __init__(self, cfg) -> None:
        super().__init__()
        self.mode = cfg.moe_route_source
        d = cfg.d_model
        if self.mode in ("prev_token", "prev_token_early"):
            self.default_h = nn.Parameter(torch.randn(d) * 0.02)  # learned route input for position 0
        if self.mode != "prev_token":
            self.early_norm = RMSNorm(d, eps=cfg.rms_norm_eps)

    # -- prev_token ---------------------------------------------------------------------------
    def shifted(self, h_final: Optional[torch.Tensor], b: int, s: int) -> torch.Tensor:
        """(b, s, d) post-final_norm hidden -> (b*s, d) route input for token t = h_{t-1}; None -> default."""
        d = self.default_h.shape[0]
        dflt = self.default_h.view(1, 1, d)
        if h_final is None:
            return dflt.expand(b, s, d).reshape(b * s, d)
        return torch.cat([dflt.expand(b, 1, d).to(h_final.dtype), h_final[:, :-1]], dim=1).reshape(b * s, d)

    # -- early_layer --------------------------------------------------------------------------
    def set_source(self, ctx: RouteCtx, x_after_first_resident: torch.Tensor) -> None:
        z = self.early_norm(x_after_first_resident)
        if self.mode == "prev_token_early":
            b, s, d = z.shape
            dflt = self.default_h.view(1, 1, d).expand(b, 1, d).to(z.dtype)
            z = torch.cat([dflt, z[:, :-1]], dim=1)
        ctx.source = z.reshape(-1, z.shape[-1])

    def route_input(self, ctx: RouteCtx) -> torch.Tensor:
        return ctx.prev_h if self.mode == "prev_token" else ctx.source


def _window_hits(idx: torch.Tensor, m: int) -> torch.Tensor:
    """idx (b, s, k): bool (b, s-1, k): selected expert at t is in the sets of tokens t-1..t-m."""
    b, s, k = idx.shape
    hit = torch.zeros(b, s - 1, k, dtype=torch.bool, device=idx.device)
    for j in range(1, m + 1):
        if s - j < 1:
            break
        prev = idx[:, : s - j]                      # token t-j for t in j..s-1
        cur = idx[:, j:]
        h = (cur.unsqueeze(-1) == prev.unsqueeze(-2)).any(-1)   # (b, s-j, k)
        hit[:, j - 1:] |= h
    return hit


def sticky_routing(probs: torch.Tensor, idx: torch.Tensor, pairs: torch.Tensor):
    """NLL of current probability mass on last token's hard top-k set.

    Targets are discrete and causal. Each adjacent pair contributes once per
    router (not once per tied loop), with no transitions across batch rows.
    Also report hard-set reuse, which the differentiable loss only proxies.
    """
    previous = idx[:, :-1].detach()
    mass = probs[:, 1:].gather(-1, previous).sum(-1)
    denom = pairs.sum().clamp_min(1)
    loss = (-mass.clamp_min(1e-9).log() * pairs).sum() / denom
    with torch.no_grad():
        overlap = (idx[:, 1:, :, None] == previous[:, :, None, :]).any(-1).float().mean(-1)
        reuse = (overlap * pairs).sum() / denom
    return loss, reuse


@torch.no_grad()
def route_telemetry(idx_steps: Sequence[torch.Tensor], b: int, s: int, num_experts: int, top_k: int,
                    capacity_factor: float, expert_bytes: int, cache_slots=(0, 1, 2)) -> Dict[str, object]:
    """Per routed step: utilisation entropy (normalised by log E), would-overflow fraction at the training
    capacity, consecutive-token reuse.  Cache model: a per-layer RDRAM cache of C expert slots keeps the
    experts of the last floor(C/k) tokens (window lower bound of LRU).  Bytes/token = INT4 expert bytes
    of cache misses summed over all routed steps (token positions >= 1)."""
    n = b * s
    cap = max(1, math.ceil(capacity_factor * n * top_k / num_experts))
    ent, ovf, reuse = [], [], []
    miss_bytes = {c: torch.zeros((), device=idx_steps[0].device) for c in cache_slots} if idx_steps else {
        c: torch.zeros(()) for c in cache_slots
    }
    for idx in idx_steps:
        i3 = idx.view(b, s, top_k)
        counts = F.one_hot(i3.reshape(-1), num_classes=num_experts).sum(0).float()
        p = counts / counts.sum()
        ent.append(-(p * torch.log(p.clamp_min(1e-12))).sum() / math.log(num_experts))
        ovf.append((counts - cap).clamp_min(0).sum() / counts.sum().clamp_min(1))
        if s > 1:
            reuse.append(_window_hits(i3, 1).float().mean())
            for c in cache_slots:
                m = c // top_k
                hit = _window_hits(i3, m).float().mean() if m >= 1 else torch.zeros((), device=i3.device)
                miss_bytes[c] = miss_bytes[c] + top_k * (1.0 - hit) * expert_bytes
    zero = torch.zeros((), device=idx_steps[0].device) if idx_steps else torch.zeros(())
    ent_mean = torch.stack(ent).mean() if ent else zero
    ent_min = torch.stack(ent).min() if ent else zero
    ovf_mean = torch.stack(ovf).mean() if ovf else zero
    reuse_mean = torch.stack(reuse).mean() if reuse else zero
    out: Dict[str, object] = {
        "entropy_per_step": ent, "overflow_per_step": ovf, "consecutive_reuse_per_step": reuse,
        "entropy_mean": ent_mean, "entropy_min": ent_min,
        "overflow_mean": ovf_mean, "consecutive_reuse_mean": reuse_mean,
        "routed_steps": len(idx_steps),
    }
    for c in cache_slots:
        out["bytes_per_token_cache%d" % c] = miss_bytes[c]
    return out


@torch.no_grad()
def expert_pass_telemetry(passes, num_experts: int, top_k: int):
    """passes: sequence of (label, idx (n, k), w (n, k)) recorded once per routed layer x pass (loop).

    Returns per pass an integer routed-token count vector per expert, the routed probability-mass share per
    expert (sum of normalized dispatch weights, sums to 1), and the dead-expert fraction; plus the window
    dead-expert fraction (experts that received no token in any pass) and total routed lookups. All
    reduction stays on device: the caller materializes with .tolist() once per log step."""
    counts, mass, dead, window, lookups = [], [], [], None, 0
    for label, idx, w in passes:
        flat = idx.detach().reshape(-1).to(torch.long)
        c = F.one_hot(flat, num_classes=num_experts).sum(0).to(torch.float32)
        wsum = w.detach().float().reshape(-1)
        m = torch.zeros(num_experts, device=flat.device, dtype=torch.float32)
        m.scatter_add_(0, flat, wsum)
        m = m / wsum.sum().clamp_min(1e-9)
        window = c if window is None else window + c
        counts.append((label, c))
        mass.append((label, m))
        dead.append((label, (c == 0).to(torch.float32).mean()))
        lookups += int(flat.numel())
    dead_window = (window == 0).to(torch.float32).mean() if window is not None else torch.zeros(())
    return {"counts_per_pass": counts, "mass_per_pass": mass, "dead_frac_per_pass": dead,
            "dead_frac_window": dead_window, "lookups": lookups, "passes": len(counts)}


def lookahead_footprint(cfg, expert_bytes: int, reuse_rate: float = 0.0) -> Dict[str, float]:
    """ANALYTIC INT4 expert traffic per token; reuse_rate = measured consecutive reuse with a 1-token cache."""
    steps = cfg.n_steps if cfg.route_mode == "per_step" else cfg.n_groups * cfg.n_physical_layers
    loads = steps * cfg.top_k
    return {"expert_bytes": expert_bytes, "expert_loads_per_token": loads,
            "bytes_per_token_no_cache": loads * expert_bytes,
            "bytes_per_token_with_reuse": loads * expert_bytes * (1.0 - reuse_rate),
            "pi_ms_per_token_14MBps": 1000.0 * loads * expert_bytes / 14e6}
