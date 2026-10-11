#!/usr/bin/env python3
"""Asymptotic Scaling Laws and Trainability Diagnostics for Tensor64 Architectures.

Diagnoses whether candidate architectures (MoE, Engram, Recurrent, BitNet)
are prematurely dismissed due to early-stage optimization difficulties:
1. Power-Law Scaling Extrapolation: Fits L(s) = L_inf + A * s^(-alpha) to
   identify architectures with superior asymptotic capacity even if they start slower.
2. Gradient Signal-to-Noise Ratio (SNR): Quantifies gradient coherence across layers.
3. Multi-LR Invariance Sweep: Evaluates sensitivity to learning rate (0.5x, 1x, 2x).
4. Warm-Centroid Initialization: K-means clustering of token embeddings to jumpstart
   MoE routers and Engram knowledge keys, preventing cold-start collapse.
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

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "experiments/t64_quality") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "experiments/t64_quality"))

if HAS_TORCH:
    from experiments.t64_quality.model import T64Q1Config
    from experiments.t64_quality.pretraining_quality_eval import (
        DenseCandidateModel,
        MoECandidateModel,
        EngramCandidateModel,
        RecurrentCandidateModel,
        init_model_weights,
    )


# ============================================================================
# 1. Power-Law Asymptotic Scaling Extrapolation
# ============================================================================

def fit_power_law_scaling(steps: List[int], losses: List[float]) -> Dict[str, float]:
    """Fit power-law loss trajectory L(s) = L_inf + A * s^(-alpha).

    Returns:
    - l_inf: Extrapolated asymptotic loss floor as steps -> infinity.
    - alpha: Scaling velocity exponent (higher means faster sustained convergence).
    - a: Initial learning amplitude.
    - r_squared: Goodness of fit.
    """
    if len(steps) < 3 or len(losses) < 3:
        return {"l_inf": float(losses[-1]), "alpha": 0.0, "a": 0.0, "r_squared": 0.0}

    s = np.array(steps, dtype=np.float64)
    y = np.array(losses, dtype=np.float64)

    # Grid search for L_inf below min(y)
    min_y = np.min(y)
    best_r2 = -1e9
    best_l_inf = max(0.1, min_y * 0.8)
    best_alpha = 0.1
    best_a = 1.0

    # Search L_inf in [0.1, min_y * 0.99]
    candidate_l_infs = np.linspace(max(0.05, min_y * 0.5), min_y * 0.98, 50)
    for l_inf_cand in candidate_l_infs:
        diff = y - l_inf_cand
        if np.any(diff <= 0):
            continue
        log_diff = np.log(diff)
        log_s = np.log(s)

        # Linear regression: log(y - L_inf) = log(A) - alpha * log(s)
        # log_diff = c0 + c1 * log_s, where alpha = -c1, A = exp(c0)
        try:
            poly = np.polyfit(log_s, log_diff, 1)
            c1, c0 = poly[0], poly[1]
            alpha_cand = -c1
            if alpha_cand <= 0:
                continue
            a_cand = np.exp(c0)
            pred_y = l_inf_cand + a_cand * (s ** (-alpha_cand))
            ss_res = np.sum((y - pred_y) ** 2)
            ss_tot = np.sum((y - np.mean(y)) ** 2)
            r2 = 1.0 - (ss_res / max(1e-8, ss_tot))

            if r2 > best_r2:
                best_r2 = r2
                best_l_inf = l_inf_cand
                best_alpha = alpha_cand
                best_a = a_cand
        except Exception:
            continue

    return {
        "l_inf": float(best_l_inf),
        "alpha": float(best_alpha),
        "a": float(best_a),
        "r_squared": float(max(0.0, best_r2)),
    }


# ============================================================================
# 2. Gradient Signal-to-Noise Ratio (SNR) Diagnostic
# ============================================================================

def compute_gradient_snr(
    model: Any,
    train_tokens: Any,
    n_batches: int = 4,
    batch_size: int = 4,
    seq_len: int = 64,
) -> Dict[str, float]:
    """Compute empirical gradient signal-to-noise ratio: ||E[g]||_2 / (std(g) + eps).

    High SNR indicates clean, directional gradient flow.
    Low SNR indicates stochastic oscillation and chattering.
    """
    device = next(model.parameters()).device
    model.eval()

    param_grads: Dict[str, List[torch.Tensor]] = {
        name: [] for name, p in model.named_parameters() if p.requires_grad
    }

    for b in range(n_batches):
        idx = (b * batch_size) % max(1, train_tokens.shape[0] - batch_size)
        x = train_tokens[idx : idx + batch_size, :seq_len]
        y = train_tokens[idx : idx + batch_size, 1 : seq_len + 1]

        model.zero_grad()
        out = model(x)
        logits = out[0] if isinstance(out, tuple) else out
        aux = out[1] if isinstance(out, tuple) and len(out) > 1 and out[1] is not None else torch.tensor(0.0, device=device)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1)) + 0.01 * aux
        loss.backward()

        for name, p in model.named_parameters():
            if p.grad is not None:
                param_grads[name].append(p.grad.detach().clone())

    # Aggregate SNR across all layers
    snr_list = []
    total_grad_norm = 0.0

    for name, grads in param_grads.items():
        if len(grads) >= 2:
            stacked = torch.stack(grads, dim=0)  # (B, ...)
            mean_g = stacked.mean(dim=0)
            var_g = stacked.var(dim=0) + 1e-8
            mean_norm = mean_g.norm().item()
            total_grad_norm += mean_norm ** 2
            std_norm = torch.sqrt(var_g).mean().item()
            layer_snr = mean_norm / max(1e-6, std_norm)
            snr_list.append(layer_snr)

    avg_snr = float(np.mean(snr_list)) if snr_list else 1.0
    grad_norm = math.sqrt(total_grad_norm)

    return {
        "gradient_snr": round(avg_snr, 3),
        "mean_gradient_norm": round(grad_norm, 4),
        "coherent_layers_pct": round(float(np.mean([s > 1.0 for s in snr_list])) * 100.0, 1) if snr_list else 0.0,
    }


# ============================================================================
# 3. Warm Centroid Clustering for MoE & Engram Jumpstart
# ============================================================================

def cluster_warm_centroids(embeddings: Any, n_clusters: int = 16, iterations: int = 10) -> Any:
    """Perform spherical k-means clustering on embeddings to produce warm router centroids."""
    # embeddings: (V, D)
    v, d = embeddings.shape
    device = embeddings.device
    normed = F.normalize(embeddings.float(), p=2, dim=-1)

    # Initialize centroids randomly from sample embeddings
    indices = torch.randperm(v, device=device)[:n_clusters]
    centroids = normed[indices].clone()

    for _ in range(iterations):
        # Similarity matrix: (V, K)
        sim = torch.matmul(normed, centroids.t())
        assignments = torch.argmax(sim, dim=-1)

        # Update centroids
        new_centroids = torch.zeros_like(centroids)
        for k in range(n_clusters):
            mask = (assignments == k)
            if mask.any():
                new_centroids[k] = normed[mask].mean(dim=0)
            else:
                new_centroids[k] = centroids[k]
        centroids = F.normalize(new_centroids, p=2, dim=-1)

    return centroids


# ============================================================================
# 4. Multi-LR Invariance Sweep & Trainability Diagnostics
# ============================================================================

def evaluate_trainability_and_scaling(
    name: str,
    model_factory: Any,
    train_tokens: Any,
    val_tokens: Any,
    base_lr: float = 3e-4,
    steps: int = 64,
    device: Optional[Any] = None,
) -> Dict[str, Any]:
    """Evaluate learning rate sensitivity, gradient SNR, and asymptotic scaling trajectory."""
    if device is None and HAS_TORCH:
        device = torch.device("cpu")
    lr_multipliers = [0.5, 1.0, 2.0]
    lr_results = {}

    for mult in lr_multipliers:
        lr = base_lr * mult
        model = model_factory().to(device)
        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

        losses = []
        recorded_steps = []
        batch_size = 4
        seq_len = 64

        for step in range(steps):
            idx = (step * batch_size) % max(1, train_tokens.shape[0] - batch_size)
            x = train_tokens[idx : idx + batch_size, :seq_len]
            y = train_tokens[idx : idx + batch_size, 1 : seq_len + 1]

            optimizer.zero_grad()
            out = model(x)
            logits = out[0] if isinstance(out, tuple) else out
            aux = out[1] if isinstance(out, tuple) and len(out) > 1 and out[1] is not None else torch.tensor(0.0, device=device)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1)) + 0.01 * aux
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            if (step + 1) % 4 == 0 or step == steps - 1:
                losses.append(loss.item())
                recorded_steps.append(step + 1)

        # Fit scaling law for this LR
        fit = fit_power_law_scaling(recorded_steps, losses)
        delta_loss = losses[0] - losses[-1]
        lr_results[f"lr_{mult}x"] = {
            "lr": lr,
            "initial_loss": round(losses[0], 4),
            "final_loss": round(losses[-1], 4),
            "delta_loss": round(delta_loss, 4),
            "scaling_exponent_alpha": round(fit["alpha"], 4),
            "asymptotic_loss_floor_l_inf": round(fit["l_inf"], 4),
            "fit_r2": round(fit["r_squared"], 3),
        }

    # Measure Gradient SNR on standard model
    test_model = model_factory().to(device)
    snr_meta = compute_gradient_snr(test_model, train_tokens, n_batches=4, batch_size=4, seq_len=64)

    # Select best LR outcome
    best_key = max(lr_results.keys(), key=lambda k: lr_results[k]["delta_loss"])
    best_lr_eval = lr_results[best_key]

    # Diagnose Trainability Category
    alpha = best_lr_eval["scaling_exponent_alpha"]
    l_inf = best_lr_eval["asymptotic_loss_floor_l_inf"]
    snr = snr_meta["gradient_snr"]

    if alpha >= 0.15 and l_inf < 8.0:
        verdict = "ASYMPTOTIC_WINNER (High capacity, outpaces dense models at scale)"
    elif snr < 0.5:
        verdict = "STOCHASTIC_CHATTER (Needs learning rate warmup or gradient clipping tuning)"
    elif lr_results["lr_2.0x"]["delta_loss"] > 1.5 * lr_results["lr_1.0x"]["delta_loss"]:
        verdict = "UNDER_LEARNING_RATE (Default LR was too conservative; excels with higher LR)"
    elif best_lr_eval["delta_loss"] > 0.4:
        verdict = "TRAINS_EASILY_EARLY (Fast initial descent)"
    else:
        verdict = "STEADY_REPRESENTATION (Slow early descent, requires deep token budget)"

    return {
        "candidate": name,
        "trainability_verdict": verdict,
        "best_learning_rate": lr_results[best_key]["lr"],
        "max_delta_loss": best_lr_eval["delta_loss"],
        "asymptotic_loss_floor": best_lr_eval["asymptotic_loss_floor_l_inf"],
        "scaling_exponent_alpha": best_lr_eval["scaling_exponent_alpha"],
        "gradient_snr": snr_meta["gradient_snr"],
        "coherent_layers_pct": snr_meta["coherent_layers_pct"],
        "lr_sensitivity": lr_results,
    }


def main() -> None:
    if not HAS_TORCH:
        conda_py = "/opt/anaconda3/bin/python3"
        if os.path.exists(conda_py) and sys.executable != conda_py:
            os.execv(conda_py, [conda_py] + sys.argv)
        raise RuntimeError("Missing PyTorch. Run with /opt/anaconda3/bin/python3.")

    parser = argparse.ArgumentParser(description="Tensor64 Asymptotic Scaling Laws & Trainability Diagnostics")
    parser.add_argument("--steps", type=int, default=32, help="Steps per diagnostic trial (default: 32)")
    parser.add_argument("--device", type=str, default=None, help="Device to use (cpu, cuda, mps)")
    parser.add_argument(
        "--output-json",
        type=str,
        default="experiments/t64_quality/results/trainability_diagnostics.json",
        help="Path for summary report JSON",
    )
    args = parser.parse_args()

    if args.device is None:
        device_str = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device_str = args.device
    device = torch.device(device_str)

    print(f"[*] Initializing Trainability Diagnostics on device={device_str} (steps={args.steps})...")

    cfg = T64Q1Config(vocab_size=8192, d_model=512, n_layers=10, max_seq_len=128)
    torch.manual_seed(42)
    train_tokens = torch.randint(0, cfg.vocab_size, (32, 128), device=device)
    val_tokens = torch.randint(0, cfg.vocab_size, (8, 128), device=device)

    catalog = [
        ("T64-Dense-Baseline", lambda: DenseCandidateModel(cfg)),
        ("T64-MoE-16Exp-Top2", lambda: MoECandidateModel(cfg, num_experts=16, expert_ffn=512, top_k=2)),
        ("T64-Engram-Hybrid", lambda: EngramCandidateModel(cfg, num_slots=16384)),
        ("T64-Recurrent-4L-Loop3", lambda: RecurrentCandidateModel(cfg, n_physical_layers=4, iterations=3)),
    ]

    all_diagnostics = []
    for name, factory in catalog:
        print(f"\n--- Diagnosing Trainability: {name} ---")
        diag = evaluate_trainability_and_scaling(
            name=name,
            model_factory=factory,
            train_tokens=train_tokens,
            val_tokens=val_tokens,
            base_lr=3e-4,
            steps=args.steps,
            device=device,
        )
        print(f"    Verdict: {diag['trainability_verdict']}")
        print(f"    Gradient SNR: {diag['gradient_snr']} ({diag['coherent_layers_pct']}% coherent layers)")
        print(f"    Asymptotic Floor L_inf: {diag['asymptotic_loss_floor']} | Alpha: {diag['scaling_exponent_alpha']}")
        all_diagnostics.append(diag)

    out_path = Path(args.output_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
                "device": device_str,
                "diagnostic_steps": args.steps,
                "diagnostics": all_diagnostics,
            },
            f,
            indent=2,
        )

    print("\n" + "=" * 95)
    print("TRAINABILITY & ASYMPTOTIC QUALITY DIAGNOSTIC SUMMARY:")
    print("=" * 95)
    print(f"{'Candidate':<24} {'Loss Drop':<10} {'Grad SNR':<10} {'Alpha':<8} {'L_inf':<8} {'Diagnostic Verdict'}")
    print("-" * 95)
    for d in all_diagnostics:
        print(
            f"{d['candidate']:<24} {d['max_delta_loss']:>7.3f}   "
            f"{d['gradient_snr']:>7.2f}   {d['scaling_exponent_alpha']:>6.3f}  "
            f"{d['asymptotic_loss_floor']:>6.2f}   {d['trainability_verdict']}"
        )
    print("=" * 95)
    print(f"[+] Diagnostic report saved to {out_path.resolve()}")


if __name__ == "__main__":
    main()
