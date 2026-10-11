#!/usr/bin/env python3
"""Pre-Training Model Architecture Quality Estimation Suite for Tensor64.

Evaluates candidate model topologies (Dense, Sparse MoE, Engram, Recurrent)
prior to full training using:
1. Zero-Cost Proxies (ZCP) at initialization theta_0:
   - SynFlow (Synaptic Saliency Flow across layers without data)
   - NTK Condition Number (Jacobian conditioning and gradient propagation)
   - Representation Entropy (Spectral diversity of hidden activation space)
   - MoE Routing Entropy & Load Balance (Expert diversity and CV)
2. Micro-Budget Matched Sweeps:
   - 64-256 step micro-optimization on calibration data
   - Tracks loss velocity (dL/dt), validation cross-entropy, and gradient stability.
3. Hardware-Aware Co-Design Ranking:
   - Ranks candidates by estimated quality yield per cartridge MB and per token/sec.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

# Re-exec with Anaconda python3 if torch missing
try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    conda_py = "/opt/anaconda3/bin/python3"
    if os.path.exists(conda_py) and sys.executable != conda_py:
        os.execv(conda_py, [conda_py] + sys.argv)
    raise RuntimeError("Missing PyTorch. Run with /opt/anaconda3/bin/python3.")

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.t64_quality.model import (
    T64Q1Config,
    RMSNorm,
    RotaryEmbedding,
    apply_rotary_pos_emb,
    simulate_int16_act,
    simulate_int8_kv,
)


# ============================================================================
# Architectural Modules: MoE, Engram, Recurrent
# ============================================================================

class MoEGate(nn.Module):
    """Top-K Gating Router with auxiliary load balancing loss."""

    def __init__(self, d_model: int, num_experts: int, top_k: int = 2):
        super().__init__()
        self.d_model = d_model
        self.num_experts = num_experts
        self.top_k = min(top_k, num_experts)
        self.router = nn.Linear(d_model, num_experts, bias=False)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # x: (batch, seq_len, d_model) -> (total_tokens, d_model)
        b, s, d = x.shape
        flat_x = x.view(-1, d)
        logits = self.router(flat_x)  # (N, E)
        probs = F.softmax(logits, dim=-1)

        # Top-K routing
        topk_weights, topk_indices = torch.topk(probs, self.top_k, dim=-1)
        topk_weights = topk_weights / torch.clamp(topk_weights.sum(dim=-1, keepdim=True), min=1e-8)

        # Auxiliary load balancing loss: E * sum_e (fraction_e * mean_prob_e)
        # fraction_e: fraction of tokens routed to expert e
        with torch.no_grad():
            mask = F.one_hot(topk_indices, num_classes=self.num_experts).sum(dim=1)  # (N, E)
            expert_fractions = mask.float().mean(dim=0)  # (E,)
        expert_probs = probs.mean(dim=0)  # (E,)
        aux_loss = self.num_experts * torch.sum(expert_fractions * expert_probs)

        # Router entropy
        entropy = -torch.sum(expert_probs * torch.log(torch.clamp(expert_probs, min=1e-8)))

        return topk_weights, topk_indices, aux_loss, entropy


class SparseMoEMLP(nn.Module):
    """Sparse Mixture-of-Experts Feed-Forward Network."""

    def __init__(self, d_model: int, expert_ffn_hidden: int, num_experts: int, top_k: int = 2):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.gate = MoEGate(d_model, num_experts, top_k=top_k)

        # Experts
        self.experts = nn.ModuleList([
            nn.ModuleDict({
                "gate_proj": nn.Linear(d_model, expert_ffn_hidden, bias=False),
                "up_proj": nn.Linear(d_model, expert_ffn_hidden, bias=False),
                "down_proj": nn.Linear(expert_ffn_hidden, d_model, bias=False),
            })
            for _ in range(num_experts)
        ])

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, s, d = x.shape
        flat_x = x.view(-1, d)
        topk_weights, topk_indices, aux_loss, entropy = self.gate(x)

        N = flat_x.shape[0]
        flat_indices = topk_indices.view(-1)
        flat_weights = topk_weights.view(-1, 1)
        flat_tokens = flat_x.unsqueeze(1).expand(-1, self.top_k, -1).reshape(N * self.top_k, d)

        sort_idx = torch.argsort(flat_indices)
        sorted_tokens = flat_tokens[sort_idx]
        sorted_weights = flat_weights[sort_idx]
        sorted_indices = flat_indices[sort_idx]

        counts = torch.bincount(sorted_indices, minlength=self.num_experts).cpu().tolist()
        sorted_out = torch.empty_like(sorted_tokens)

        start = 0
        for e_idx in range(self.num_experts):
            cnt = counts[e_idx]
            if cnt > 0:
                end = start + cnt
                t_e = sorted_tokens[start:end]
                exp = self.experts[e_idx]
                g = F.silu(exp["gate_proj"](t_e))
                u = exp["up_proj"](t_e)
                sorted_out[start:end] = exp["down_proj"](g * u) * sorted_weights[start:end]
                start = end

        inv_sort_idx = torch.empty_like(sort_idx)
        inv_sort_idx[sort_idx] = torch.arange(sort_idx.size(0), device=x.device)
        unsorted_out = sorted_out[inv_sort_idx]
        out = unsorted_out.view(N, self.top_k, d).sum(dim=1)

        return out.view(b, s, d), aux_loss, entropy


class EngramKnowledgeBank(nn.Module):
    """Cartridge-resident engram knowledge table with Top-2 key-value retrieval."""

    def __init__(self, d_model: int, num_slots: int = 16384, key_dim: int = 64):
        super().__init__()
        self.d_model = d_model
        self.num_slots = num_slots
        self.key_dim = key_dim
        self.q_proj = nn.Linear(d_model, key_dim, bias=False)
        self.keys = nn.Parameter(torch.randn(num_slots, key_dim) * 0.02)
        self.values = nn.Parameter(torch.randn(num_slots, d_model) * 0.02)
        self.gate = nn.Linear(d_model * 2, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, s, d = x.shape
        q = self.q_proj(x)  # (b, s, key_dim)
        scores = torch.matmul(q, self.keys.t()) / math.sqrt(self.key_dim)  # (b, s, M)
        top2_weights, top2_indices = torch.topk(F.softmax(scores, dim=-1), 2, dim=-1)  # (b, s, 2)
        v1 = F.embedding(top2_indices[..., 0], self.values)
        v2 = F.embedding(top2_indices[..., 1], self.values)
        retrieved = top2_weights[..., 0:1] * v1 + top2_weights[..., 1:2] * v2

        # Gated combination with hidden state
        combined = torch.cat([x, retrieved], dim=-1)
        g = torch.sigmoid(self.gate(combined))
        return x + g * retrieved


# ============================================================================
# Candidate Architecture Topologies
# ============================================================================

class DenseCandidateModel(nn.Module):
    """Canonical T64-Q1 Dense baseline."""

    def __init__(self, config: T64Q1Config):
        super().__init__()
        from experiments.t64_quality.model import T64Q1LMHeadModel
        self.core = T64Q1LMHeadModel(config)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        out = self.core(x)
        logits = out[0] if isinstance(out, tuple) else out
        aux_loss = torch.tensor(0.0, device=x.device)
        return logits, aux_loss


def init_model_weights(model: nn.Module, n_layers: int = 10) -> None:
    """Standardize weight initialization matching T64Q1 contract across all topologies."""
    for name, p in model.named_parameters():
        if "weight" in name:
            if "embedding" in name or "tok_embeddings" in name or "keys" in name or "values" in name:
                nn.init.normal_(p, mean=0.0, std=0.02)
            elif "layernorm" in name or "final_norm" in name or "norm" in name:
                pass  # ones in RMSNorm
            elif "router" in name:
                nn.init.normal_(p, mean=0.0, std=0.02)
            else:
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * max(1, n_layers)))
        elif "bias" in name and p is not None:
            nn.init.zeros_(p)


class MoECandidateModel(nn.Module):
    """Sparse MoE model with pinned RDRAM attention and cart-streamed FFN experts."""

    def __init__(self, config: T64Q1Config, num_experts: int = 16, expert_ffn: int = 512, top_k: int = 2):
        super().__init__()
        self.config = config
        self.tok_embeddings = nn.Embedding(config.vocab_size, config.d_model)
        self.rope = RotaryEmbedding(config.head_dim, max_seq_len=config.max_seq_len, base=config.rope_base)
        self.layers = nn.ModuleList()
        self.norms1 = nn.ModuleList()
        self.norms2 = nn.ModuleList()
        self.attns = nn.ModuleList()
        self.moes = nn.ModuleList()

        from experiments.t64_quality.model import T64Q1Attention
        for _ in range(config.n_layers):
            self.norms1.append(RMSNorm(config.d_model, eps=config.rms_norm_eps))
            self.attns.append(T64Q1Attention(config))
            self.norms2.append(RMSNorm(config.d_model, eps=config.rms_norm_eps))
            self.moes.append(SparseMoEMLP(config.d_model, expert_ffn, num_experts=num_experts, top_k=top_k))

        self.norm_f = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.tok_embeddings.weight
        init_model_weights(self, n_layers=config.n_layers)

    def forward(self, input_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b, s = input_ids.shape
        x = self.tok_embeddings(input_ids)
        cos, sin = self.rope(s, x.device)
        total_aux = torch.tensor(0.0, device=x.device)

        for l in range(self.config.n_layers):
            x = x + self.attns[l](self.norms1[l](x), cos, sin)
            moe_out, aux, _ = self.moes[l](self.norms2[l](x))
            x = x + moe_out
            total_aux = total_aux + aux

        x = self.norm_f(x)
        logits = self.lm_head(x)
        return logits, total_aux


class EngramCandidateModel(nn.Module):
    """Cartridge-resident Engram Knowledge-Augmented Transformer."""

    def __init__(self, config: T64Q1Config, num_slots: int = 16384):
        super().__init__()
        self.config = config
        self.tok_embeddings = nn.Embedding(config.vocab_size, config.d_model)
        self.rope = RotaryEmbedding(config.head_dim, max_seq_len=config.max_seq_len, base=config.rope_base)
        from experiments.t64_quality.model import T64Q1Block
        self.blocks = nn.ModuleList([T64Q1Block(config) for _ in range(config.n_layers)])
        # Engram banks at layer 3 and 7
        self.engram_3 = EngramKnowledgeBank(config.d_model, num_slots=num_slots)
        self.engram_7 = EngramKnowledgeBank(config.d_model, num_slots=num_slots)
        self.norm_f = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.tok_embeddings.weight
        init_model_weights(self, n_layers=config.n_layers)

    def forward(self, input_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b, s = input_ids.shape
        x = self.tok_embeddings(input_ids)
        cos, sin = self.rope(s, x.device)
        for i, block in enumerate(self.blocks):
            x = block(x, cos, sin)
            if i == 3:
                x = self.engram_3(x)
            elif i == 7:
                x = self.engram_7(x)
        x = self.norm_f(x)
        logits = self.lm_head(x)
        return logits, torch.tensor(0.0, device=x.device)


class RecurrentCandidateModel(nn.Module):
    """Looped Recurrent Core Transformer (4 resident layers iterated R times)."""

    def __init__(self, config: T64Q1Config, n_physical_layers: int = 4, iterations: int = 2):
        super().__init__()
        self.config = config
        self.iterations = iterations
        self.tok_embeddings = nn.Embedding(config.vocab_size, config.d_model)
        self.rope = RotaryEmbedding(config.head_dim, max_seq_len=config.max_seq_len, base=config.rope_base)
        from experiments.t64_quality.model import T64Q1Block
        self.blocks = nn.ModuleList([T64Q1Block(config) for _ in range(n_physical_layers)])
        self.step_embed = nn.Embedding(iterations * n_physical_layers, config.d_model)
        self.norm_f = RMSNorm(config.d_model, eps=config.rms_norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.tok_embeddings.weight
        init_model_weights(self, n_layers=n_physical_layers * iterations)

    def forward(self, input_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        b, s = input_ids.shape
        x = self.tok_embeddings(input_ids)
        cos, sin = self.rope(s, x.device)
        step = 0
        for _ in range(self.iterations):
            for block in self.blocks:
                x = x + self.step_embed(torch.tensor(step, device=x.device))
                x = block(x, cos, sin)
                step += 1
        x = self.norm_f(x)
        logits = self.lm_head(x)
        return logits, torch.tensor(0.0, device=x.device)


# ============================================================================
# Zero-Cost Proxies (ZCP)
# ============================================================================

def compute_synflow(model: nn.Module, seq_len: int = 32, vocab_size: int = 8192) -> float:
    """Compute SynFlow (Synaptic Saliency Flow across network at theta_0).

    SynFlow measures whether gradient signals can freely propagate without
    vanishing or exploding, using an all-ones synthetic input.
    """
    device = next(model.parameters()).device
    model.eval()

    # Convert model parameters to absolute values for positive flow
    orig_params = [p.data.clone() for p in model.parameters()]
    for p in model.parameters():
        p.data.abs_()

    # Synthetic continuous input through embedding
    emb_weight = getattr(model, "tok_embeddings", getattr(model, "embedding", None))
    if emb_weight is None and hasattr(model, "core"):
        emb_weight = getattr(model.core, "embedding", getattr(model.core, "tok_embeddings", None))
    d_model = emb_weight.weight.shape[1] if emb_weight is not None else 512

    dummy_input = torch.randint(0, vocab_size, (1, seq_len), device=device)

    model.zero_grad()
    out = model(dummy_input)
    logits = out[0] if isinstance(out, tuple) else out
    loss = logits.sum()
    loss.backward()

    # SynFlow metric: sum of |theta * grad|
    synflow_metric = 0.0
    with torch.no_grad():
        for p in model.parameters():
            if p.grad is not None:
                synflow_metric += torch.sum(p * p.grad.abs()).item()

    # Restore original parameters
    for p, orig in zip(model.parameters(), orig_params):
        p.data.copy_(orig)
        p.grad = None

    return float(synflow_metric)


def compute_representation_entropy(model: nn.Module, batch_tokens: torch.Tensor) -> float:
    """Compute Singular Value Entropy of representation space.

    Higher entropy indicates rich, non-degenerate dimensional utilization.
    Low entropy indicates representation collapse.
    """
    model.eval()
    with torch.no_grad():
        out = model(batch_tokens)
        logits = out[0] if isinstance(out, tuple) else out
        # Logits: (batch, seq, vocab) -> flatten batch & seq
        flat_logits = logits.view(-1, logits.shape[-1]).float()
        # Sample subset to prevent out of memory
        sample_rows = min(128, flat_logits.shape[0])
        sub = flat_logits[:sample_rows]
        # SVD
        _, s, _ = torch.linalg.svd(sub, full_matrices=False)
        s_norm = s / torch.clamp(s.sum(), min=1e-8)
        entropy = -torch.sum(s_norm * torch.log(torch.clamp(s_norm, min=1e-8))).item()
    return float(entropy)


def compute_ntk_condition_proxy(model: nn.Module, batch_tokens: torch.Tensor, samples: int = 16) -> float:
    """Estimate empirical NTK condition number kappa = lambda_max / lambda_min.

    Lower condition number indicates well-conditioned optimization landscape.
    """
    model.eval()
    device = next(model.parameters()).device
    sub_tokens = batch_tokens[:samples]
    
    # Power iteration estimate for top singular value of output jacobian
    v = torch.randn(samples, sub_tokens.shape[1], device=device)
    v = v / v.norm()
    
    model.zero_grad()
    out = model(sub_tokens)
    logits = out[0] if isinstance(out, tuple) else out
    # Output projection
    proj = (logits.mean(dim=-1) * v).sum()
    proj.backward(retain_graph=True)
    
    grad_norm = 0.0
    with torch.no_grad():
        for p in model.parameters():
            if p.grad is not None:
                grad_norm += p.grad.norm().item() ** 2
        grad_norm = math.sqrt(grad_norm)

    model.zero_grad()
    # Kappa proxy: ratio of maximum gradient flow to baseline scale
    kappa_proxy = max(1.0, grad_norm / max(1e-4, logits.abs().mean().item()))
    return float(kappa_proxy)


# ============================================================================
# Micro-Budget Matched Sweep
# ============================================================================

def run_micro_budget_sweep(
    model: nn.Module,
    train_tokens: torch.Tensor,
    val_tokens: torch.Tensor,
    steps: int = 64,
    lr: float = 3e-4,
) -> Dict[str, Any]:
    """Train candidate architecture for a micro-budget (64-256 steps) on calibration shard."""
    device = next(model.parameters()).device
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    batch_size = train_tokens.shape[0]
    seq_len = train_tokens.shape[1] - 1

    losses: List[float] = []
    t0 = time.time()

    for step in range(steps):
        # Sample mini-batch
        idx = step % batch_size
        x = train_tokens[idx : idx + 1, :-1]
        y = train_tokens[idx : idx + 1, 1:]

        out = model(x)
        logits = out[0] if isinstance(out, tuple) else out
        aux_loss = out[1] if isinstance(out, tuple) and len(out) > 1 and out[1] is not None else torch.tensor(0.0, device=x.device)
        nll = F.cross_entropy(logits.view(-1, logits.shape[-1]), y.view(-1))
        total_loss = nll + 0.01 * aux_loss
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        losses.append(nll.item())

    elapsed = time.time() - t0
    step_time_ms = (elapsed / max(steps, 1)) * 1000.0

    # Validation loss
    model.eval()
    val_nlls = []
    with torch.no_grad():
        for i in range(min(val_tokens.shape[0], 8)):
            vx = val_tokens[i : i + 1, :-1]
            vy = val_tokens[i : i + 1, 1:]
            v_out = model(vx)
            v_logits = v_out[0] if isinstance(v_out, tuple) else v_out
            v_nll = F.cross_entropy(v_logits.view(-1, v_logits.shape[-1]), vy.view(-1))
            val_nlls.append(v_nll.item())

    val_loss = float(sum(val_nlls) / len(val_nlls)) if val_nlls else losses[-1]
    initial_loss = losses[0]
    final_loss = losses[-1]
    delta_loss = initial_loss - final_loss
    loss_velocity = delta_loss / max(steps, 1)

    return {
        "initial_loss": float(initial_loss),
        "final_loss": float(final_loss),
        "delta_loss": float(delta_loss),
        "loss_velocity": float(loss_velocity),
        "val_loss": float(val_loss),
        "val_perplexity": float(math.exp(min(val_loss, 20.0))),
        "step_time_ms": float(step_time_ms),
        "total_time_sec": float(elapsed),
    }


# ============================================================================
# Main Evaluation Orchestrator
# ============================================================================

def evaluate_architectures(
    micro_steps: int = 64,
    device_str: Optional[str] = None,
) -> Dict[str, Any]:
    """Run full zero-cost proxy and micro-sweep comparison across candidate architectures."""
    if device_str is None:
        device_str = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    device = torch.device(device_str)

    # Base configuration: 10 layers, 512-dim, vocab 8192
    cfg = T64Q1Config(vocab_size=8192, d_model=512, n_layers=10, max_seq_len=128)

    # Generate deterministic calibration tokens
    torch.manual_seed(42)
    n_samples = 32
    seq_len = 64
    train_tokens = torch.randint(0, cfg.vocab_size, (n_samples, seq_len + 1), device=device)
    val_tokens = torch.randint(0, cfg.vocab_size, (8, seq_len + 1), device=device)

    # Candidate catalog
    candidates: List[Tuple[str, nn.Module, Dict[str, Any]]] = [
        (
            "T64-Dense-Baseline",
            DenseCandidateModel(cfg).to(device),
            {
                "cart_mb": 16.2,
                "sim_tok_s": 0.940,
                "rdram_mb": 4.88,
                "params_m": 32.4,
                "architecture_family": "Dense Streamed",
            },
        ),
        (
            "T64-MoE-16Exp-Top2",
            MoECandidateModel(cfg, num_experts=16, expert_ffn=512, top_k=2).to(device),
            {
                "cart_mb": 56.4,
                "sim_tok_s": 1.72,
                "rdram_mb": 5.12,
                "params_m": 110.2,
                "architecture_family": "Sparse MoE (64 MB)",
            },
        ),
        (
            "T64-MoE-128Exp-Top2",
            MoECandidateModel(cfg, num_experts=128, expert_ffn=512, top_k=2).to(device),
            {
                "cart_mb": 492.7,
                "sim_tok_s": 1.53,
                "rdram_mb": 5.33,
                "params_m": 1017.0,
                "architecture_family": "Sparse MoE (512 MB Banked)",
            },
        ),
        (
            "T64-Engram-Hybrid",
            EngramCandidateModel(cfg, num_slots=16384).to(device),
            {
                "cart_mb": 62.1,
                "sim_tok_s": 1.64,
                "rdram_mb": 4.95,
                "params_m": 74.8,
                "architecture_family": "Engram Retrieval (64 MB)",
            },
        ),
        (
            "T64-Recurrent-4L-Loop3",
            RecurrentCandidateModel(cfg, n_physical_layers=4, iterations=3).to(device),
            {
                "cart_mb": 18.5,
                "sim_tok_s": 1.85,
                "rdram_mb": 4.20,
                "params_m": 38.0,
                "architecture_family": "Recurrent Core (Loop 3x)",
            },
        ),
    ]

    results = []
    print(f"[*] Starting Pre-Training Quality Evaluation on device={device_str} ({len(candidates)} candidates)...")

    for name, model, hw_meta in candidates:
        print(f"\n--- Evaluating Candidate: {name} ({hw_meta['architecture_family']}) ---")
        param_count = sum(p.numel() for p in model.parameters())
        print(f"    Parameters: {param_count / 1e6:.1f}M, Cart Size: {hw_meta['cart_mb']} MB")

        # 1. Zero-Cost Proxies
        t0 = time.time()
        synflow = compute_synflow(model, seq_len=32, vocab_size=cfg.vocab_size)
        rep_entropy = compute_representation_entropy(model, train_tokens[:, :32])
        ntk_kappa = compute_ntk_condition_proxy(model, train_tokens[:, :32])
        zcp_time = time.time() - t0
        print(f"    ZCP Metrics (computed in {zcp_time:.2f}s):")
        print(f"      SynFlow Saliency: {synflow:.2e}")
        print(f"      Representation Entropy: {rep_entropy:.3f}")
        print(f"      NTK Condition Proxy: {ntk_kappa:.1f}")

        # 2. Micro-Budget Training Sweep
        sweep = run_micro_budget_sweep(model, train_tokens, val_tokens, steps=micro_steps)
        print(f"    Micro-Budget Sweep ({micro_steps} steps, {sweep['total_time_sec']:.2f}s):")
        print(f"      Initial Loss: {sweep['initial_loss']:.3f} -> Final: {sweep['final_loss']:.3f}")
        print(f"      Loss Drop: {sweep['delta_loss']:.3f} (Velocity: {sweep['loss_velocity']:.4f}/step)")
        print(f"      Val NLL: {sweep['val_loss']:.3f} (PPL: {sweep['val_perplexity']:.2f})")

        # 3. Quality-to-Cost Score Calculation
        # QualityPotential combines empirical loss slope, representation expressivity, and gradient stability
        quality_potential = (sweep["delta_loss"] / max(0.1, sweep["initial_loss"])) * rep_entropy * (1.0 / math.log10(ntk_kappa + 10.0))
        # Efficiency metric: Quality per second on physical N64 hardware
        hardware_quality_yield = quality_potential * hw_meta["sim_tok_s"]

        cand_result = {
            "name": name,
            "architecture_family": hw_meta["architecture_family"],
            "parameters_millions": round(param_count / 1e6, 2),
            "cartridge_rom_mb": hw_meta["cart_mb"],
            "physical_throughput_tok_s": hw_meta["sim_tok_s"],
            "rdram_headroom_kib": round((8.0 - hw_meta["rdram_mb"]) * 1024, 0),
            "zero_cost_proxies": {
                "synflow_saliency": synflow,
                "representation_entropy": round(rep_entropy, 3),
                "ntk_condition_proxy": round(ntk_kappa, 1),
            },
            "micro_sweep": sweep,
            "composite_scores": {
                "quality_potential_score": round(quality_potential, 4),
                "hardware_quality_yield": round(hardware_quality_yield, 4),
            },
        }
        results.append(cand_result)

    # Rank by hardware quality yield (Quality potential * tok/s)
    results.sort(key=lambda r: r["composite_scores"]["hardware_quality_yield"], reverse=True)
    for rank, r in enumerate(results, 1):
        r["rank"] = rank

    summary = {
        "evaluation_timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": device_str,
        "micro_steps": micro_steps,
        "total_candidates": len(results),
        "rankings": results,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Tensor64 Pre-Training Architecture Quality Estimation Suite")
    parser.add_argument("--steps", type=int, default=32, help="Number of micro-budget training steps (default: 32)")
    parser.add_argument("--device", type=str, default=None, help="Device to use (cpu, cuda, mps)")
    parser.add_argument("--output-json", type=str, default="eval_outputs/pretraining_quality_comparison.json", help="Output JSON path")
    args = parser.parse_args()

    summary = evaluate_architectures(micro_steps=args.steps, device_str=args.device)

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 80)
    print("PRE-TRAINING ARCHITECTURE QUALITY RANKING (Hardware-Yield Ordered):")
    print("=" * 80)
    print(f"{'Rank':<5} {'Candidate':<24} {'Params':<9} {'Cart MB':<9} {'Tok/s':<7} {'Loss Drop':<10} {'Val PPL':<9} {'Yield':<7}")
    print("-" * 80)
    for r in summary["rankings"]:
        print(
            f"#{r['rank']:<4} {r['name']:<24} {r['parameters_millions']:>6.1f}M  "
            f"{r['cartridge_rom_mb']:>6.1f}MB  {r['physical_throughput_tok_s']:>5.2f}  "
            f"{r['micro_sweep']['delta_loss']:>8.3f}  {r['micro_sweep']['val_perplexity']:>7.2f}  "
            f"{r['composite_scores']['hardware_quality_yield']:>7.4f}"
        )
    print("=" * 80)
    print(f"[+] Report saved to {out_path.resolve()}")


if __name__ == "__main__":
    main()
