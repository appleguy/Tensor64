#!/usr/bin/env python3
"""SCO-635 router-capacity probe v1 (HOST, CPU-only, no training, no GPU).

Explains the 0.456-0.571 ``expert_drop_frac`` observed in the SCO-513
r128/r192 readiness run (192 padded positions per update, 10 experts,
top-1, capacity factor 2.0, ``prev_token_early`` per-layer routing) and
recommends tokens-per-batch / capacity factor for the matched CE run.

Evidence classes
----------------
- ANALYTIC: exact expected drop for uniform independent top-1 routing
  (balls-into-bins with per-expert capacity), plus a concentrated-router
  scenario and an identical-pad scenario.
- HOST: measured drop from the SAME ``T64CSHybrid`` router/capacity/dispatch
  code at reduced hidden size (d_model 64 vs 512; identical 10-expert top-1
  ``prev_token_early`` per-layer shape), random init seeds 0-4, no_grad
  train-mode forwards, tokens per batch {64, 192, 512, 2048, 8192} x
  capacity factor {1.0, 1.25, 2.0}, all-valid and padded (1/3 valid, 2/3
  PAD) inputs.  Per routed call the actual top-1 indices are captured with a
  read-only temporary ``_route`` wrapper (restored immediately after) and
  drops are split into valid vs padded positions by replicating the exact
  first-come keep rule of ``StreamedExpertPool.forward``.

Nothing in this file edits model code, rank_pair runners or checkpoints.
It is not a quality comparison and it is not PHYS evidence.

Code under audit (canonical checkout, main):
- capacity:        experiments/t64_quality/t64cs_hybrid.py:573
- drop counting:   experiments/t64_quality/t64cs_hybrid.py:270-313
- step metric:     experiments/t64_quality/t64cs_hybrid.py:715
- routing source:  experiments/t64_quality/moe_lookahead.py:77-83
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid  # noqa: E402

# --- geometry: identical MoE shape to the readiness draft, reduced hidden ---
MOE_SHAPE = dict(
    vocab_size=256,
    d_model=64,  # reduced from 512 (readiness draft); router/dispatch code unchanged
    n_heads=2, n_kv_heads=1, head_dim=32,
    max_seq_len=512,
    n_physical_layers=2, loops=2, n_groups=5,  # 10 routers, per_layer -> route at r==0 only
    shared_ffn_hidden=64,
    num_experts=10, expert_ffn_hidden=64,
    top_k=1,
    use_moe=True, use_engram=False,
    route_mode="per_layer",
    moe_route_source="prev_token_early",
    moe_top1_raw_gate=True,  # readiness draft setting
)
SEEDS = (0, 1, 2, 3, 4)
NS = (64, 192, 512, 2048, 8192)
CAPS = (1.0, 1.25, 2.0)
MODES = ("full", "padded")
PAD_ID = 1
E = 10
K = 1
# Observed readiness-run values (EXECUTE_v1_AGGREGATE.json, steps 1-4).
OBSERVED_R128 = (0.4557291567325592, 0.5291666388511658, 0.4885416626930237, 0.5713541507720947)
OBSERVED_R192 = (0.4557291567325592, 0.5291666388511658, 0.4911458194255829, 0.5625)

# --------------------------------------------------------------------------
# ANALYTIC: balls into bins with per-expert capacity
# --------------------------------------------------------------------------

def capacity(n: int, f: float, top_k: int = K, experts: int = E) -> int:
    """Exact training capacity, mirrors t64cs_hybrid.py:573 (self.training branch)."""
    return max(1, math.ceil(f * n * top_k / experts))


def binom_tail_expectation(n: int, p: float, C: int) -> float:
    """E[(Bin(n,p) - C)_+] by log-space tail sum (stable for tiny tails)."""
    if C >= n or p <= 0.0:
        return 0.0
    if p >= 1.0:  # deterministic: X = n
        return float(max(0, n - C))
    logp = (math.lgamma(n + 1) - math.lgamma(C + 2) - math.lgamma(n - C)
            + (C + 1) * math.log(p) + (n - C - 1) * math.log1p(-p))
    acc, j = 0.0, C + 1
    while j <= n:
        term = (j - C) * math.exp(logp)
        if term == 0.0:  # underflow: remainder of the tail is negligible
            break
        acc += term
        if j < n:
            logp += math.log((n - j) / (j + 1)) + math.log(p / (1.0 - p))
        j += 1
    return acc


def uniform_expected_drop(n: int, f: float) -> float:
    """E[drop fraction] under independent uniform top-1 routing, all p_e = 1/E."""
    C = capacity(n, f)
    return E * binom_tail_expectation(n, 1.0 / E, C) / n


def concentrated_expected_drop(n: int, f: float, q: float) -> float:
    """One expert takes share q, the other nine share (1-q) uniformly."""
    C = capacity(n, f)
    return (binom_tail_expectation(n, q, C)
            + 9 * binom_tail_expectation(n, (1.0 - q) / 9, C)) / n


def pads_to_one_expert_drop(n: int, f: float, m_valid: int) -> float:
    """P = n-m identical pad positions all routed to expert 0; m valid uniform.

    Exact expectation: pads are deterministic, valid counts Bin(m, 0.1)."""
    C = capacity(n, f)
    P = n - m_valid
    # expert 0: P + Bin(m, 0.1); sum over j analytically (small m range is fine)
    from math import comb, log, lgamma
    acc0 = 0.0
    for j in range(0, m_valid + 1):
        if j == 0 or j == m_valid:
            lp = lgamma(m_valid + 1) - lgamma(j + 1) - lgamma(m_valid - j + 1) \
                + j * log(0.1) + (m_valid - j) * log(0.9)
        else:
            lp = lgamma(m_valid + 1) - lgamma(j + 1) - lgamma(m_valid - j + 1) \
                + j * log(0.1) + (m_valid - j) * log(0.9)
        acc0 += max(0, P + j - C) * math.exp(lp)
    others = 9 * binom_tail_expectation(m_valid, 0.1, C)
    return (acc0 + others) / n


def q_for_observed(n: int, f: float, observed: float) -> float | None:
    """Bisect the single-expert share q whose concentrated expectation matches."""
    lo, hi = 0.2, 1.0
    if concentrated_expected_drop(n, f, hi) < observed:
        return None
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if concentrated_expected_drop(n, f, mid) < observed:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)

# --------------------------------------------------------------------------
# HOST: run the real model code and capture per-call routing decisions
# --------------------------------------------------------------------------

def build_model(seed: int) -> T64CSHybrid:
    torch.manual_seed(seed)
    return T64CSHybrid(T64CSConfig(capacity_factor=2.0, **MOE_SHAPE))


def make_input(n: int, mode: str, seed: int):
    g = torch.Generator().manual_seed(seed * 100003 + n)
    if n <= 512:
        b, s = 1, n
    elif n == 2048:
        b, s = 4, 512
    else:
        b, s = 16, 512
    x = torch.randint(2, 256, (b, s), generator=g)
    valid = torch.ones(b, s, dtype=torch.bool)
    if mode == "padded":
        m_r = math.ceil(s / 3)
        x[:, m_r:] = PAD_ID
        valid[:, m_r:] = False
    return x, valid


class RouteCapture:
    """Read-only temporary _route wrapper; restores the original on exit."""

    def __init__(self, model: T64CSHybrid):
        self.model = model
        self.calls = []

    def __enter__(self):
        if "_route" in self.model.__dict__:
            raise RuntimeError("_route already shadowed")
        self.original = self.model._route

        def wrapped(router, h, collect_stats=True):
            idx, w, balance, z, pt = self.original(router, h, collect_stats=collect_stats)
            self.calls.append(idx.detach().cpu().clone())
            return idx, w, balance, z, pt

        self.model._route = wrapped
        return self

    def __exit__(self, *exc):
        # The original is the class-level method; deleting the instance
        # shadow restores it (re-assigning would shadow it again).
        del self.model._route


def first_come_keep(ids: np.ndarray, C: int) -> np.ndarray:
    """Replicate _expert_positions/keep (t64cs_hybrid.py:231-243,285) in numpy."""
    n = ids.shape[0]
    order = np.argsort(ids, kind="stable")
    sorted_ids = ids[order]
    boundaries = np.concatenate(([0], np.where(np.diff(sorted_ids) != 0)[0] + 1, [n]))
    lengths = np.diff(boundaries)
    pos_sorted = np.arange(n) - np.repeat(boundaries[:-1], lengths)
    pos = np.empty(n, dtype=np.int64)
    pos[order] = pos_sorted
    return pos < C


def analyze_call(idx: torch.Tensor, valid: np.ndarray, n: int, f: float,
                 b: int, s: int) -> dict:
    C = capacity(n, f)
    ids = idx.reshape(-1).numpy().astype(np.int64)
    counts = np.bincount(ids, minlength=E)
    keep = first_come_keep(ids, C)
    drop_total = int((~keep).sum())
    valid_dropped = int((~keep & valid).sum())
    pad_dropped = int((~keep & ~valid).sum())
    valid_counts = np.bincount(ids[valid], minlength=E)
    pad_counts = np.bincount(ids[~valid], minlength=E)
    # masked counterfactual (NOT what the code does): capacity recomputed on
    # valid positions only, C(m) = ceil(f*m/E)
    m = int(valid.sum())
    C_m = capacity(m, f) if m else 0
    masked_drop = int(np.maximum(valid_counts - C_m, 0).sum()) / m if m else 0.0
    # adjacent same-expert match within rows (independent-uniform baseline 0.1)
    v2 = ids.reshape(b, s)
    adj = float((v2[:, 1:] == v2[:, :-1]).mean()) if s > 1 else 0.0
    return {
        "capacity": C,
        "drop_count": drop_total,
        "dropped_fraction": drop_total / n,
        "valid_dropped": valid_dropped,
        "pad_dropped": pad_dropped,
        "counts": counts.tolist(),
        "valid_counts": valid_counts.tolist(),
        "pad_counts": pad_counts.tolist(),
        "max_expert_share": float(counts.max() / n),
        "masked_counterfactual_drop": masked_drop,
        "adjacent_same_expert_match": adj,
    }


def run_cell(model: T64CSHybrid, n: int, f: float, mode: str, seed: int) -> dict:
    x, valid = make_input(n, mode, seed)
    b, s = x.shape
    model.cfg.capacity_factor = f
    model.train()
    with RouteCapture(model) as cap:
        with torch.no_grad():
            model(x)
    stats = dict(model.last_stats)
    if len(cap.calls) != 10:
        raise RuntimeError("expected 10 routed calls (5 groups x 2 layers, r==0)")
    calls = [analyze_call(idx, valid.reshape(-1).numpy(), n, f, b, s)
             for idx in cap.calls]
    mean_drop = float(np.mean([c["dropped_fraction"] for c in calls]))
    reconcile = abs(mean_drop - stats["expert_drop_frac"])
    if reconcile > 1e-6:
        raise RuntimeError("telemetry reconciliation failed: %.3g" % reconcile)
    return {
        "n": n, "capacity_factor": f, "mode": mode, "seed": seed,
        "batch": b, "seq": s,
        "valid_positions": int(valid.sum()), "pad_positions": n - int(valid.sum()),
        "capacity": capacity(n, f),
        "model_reported_drop": stats["expert_drop_frac"],
        "reconcile_abs_diff": reconcile,
        "mean_dropped_fraction": mean_drop,
        "per_call_dropped": [c["dropped_fraction"] for c in calls],
        "max_expert_share_mean": float(np.mean([c["max_expert_share"] for c in calls])),
        "max_expert_share_max": max(c["max_expert_share"] for c in calls),
        "adjacent_match_mean": float(np.mean([c["adjacent_same_expert_match"] for c in calls])),
        "pad_share_of_dropped_mean": float(np.mean(
            [c["pad_dropped"] / c["drop_count"] if c["drop_count"] else 0.0 for c in calls])),
        "masked_counterfactual_drop_mean": float(np.mean(
            [c["masked_counterfactual_drop"] for c in calls])),
        "router_balance": stats["router_balance"],
    }


def zeroed_router_cell(n: int, f: float, mode: str) -> dict:
    """Deterministic end-to-end check of capacity + counting.

    Zeroed router weights -> uniform logits -> top-1 tie resolves to expert 0
    for every position -> X_0 = n, drop must equal (n - C)/n to float32
    accuracy, for any input content (valid or padded)."""
    torch.manual_seed(0)
    model = T64CSHybrid(T64CSConfig(capacity_factor=f, **MOE_SHAPE))
    for r in model.routers:
        r.weight.data.zero_()  # leaf Parameter: avoid in-place autograd error
    x, valid = make_input(n, mode, 0)
    model.train()
    with torch.no_grad():
        model(x)
    C = capacity(n, f)
    expected = (n - C) / n
    actual = float(model.last_stats["expert_drop_frac"])
    # The model computes dropped in float32 (t64cs_hybrid.py:313); non-binary
    # fractions like 172/192 round at ~1e-8, so parity is float32-accurate.
    return {"n": n, "capacity_factor": f, "mode": mode, "capacity": C,
            "expected_drop": expected, "model_drop": actual,
            "parity": abs(actual - expected) < 1e-6}


def analytic_table() -> list:
    rows = []
    for n in NS:
        m = 0
        for b, s in ((1, n), (4, 512), (16, 512)):
            if b * s == n:
                m = math.ceil(s / 3) * b
                break
        for f in CAPS:
            rows.append({
                "n": n, "capacity_factor": f, "capacity": capacity(n, f),
                "uniform_expected_drop": uniform_expected_drop(n, f),
                "concentrated_q070_expected_drop": concentrated_expected_drop(n, f, 0.70),
                "pads_one_third_valid_expected_drop": pads_to_one_expert_drop(n, f, m),
            })
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--quick", action="store_true",
                    help="reduced grid for tests (n in {64,192}, seeds {0,1})")
    args = ap.parse_args()
    if args.out.exists() or args.out.is_symlink():
        raise SystemExit("create-only output exists: " + str(args.out))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.mkdir(mode=0o700)
    torch.set_num_threads(args.threads)

    seeds = (0, 1) if args.quick else SEEDS
    ns = (64, 192) if args.quick else NS
    started = time.monotonic()
    cells = []
    for seed in seeds:
        model = build_model(seed)
        for n in ns:
            for f in CAPS:
                for mode in MODES:
                    cell = run_cell(model, n, f, mode, seed)
                    cells.append(cell)
                    print("CELL", json.dumps({k: cell[k] for k in
                          ("seed", "n", "capacity_factor", "mode",
                           "model_reported_drop", "max_expert_share_mean",
                           "pad_share_of_dropped_mean")}), flush=True)
        del model
    zeroed = [zeroed_router_cell(n, f, mode) for n in (64, 192, 512)
              for f in CAPS for mode in MODES]
    for z in zeroed:
        if not z["parity"]:
            raise RuntimeError("zeroed-router parity failed: %s" % z)

    doc = {
        "schema": "sco635-router-capacity-probe-v1",
        "evidence": "HOST (measured cells) + ANALYTIC (expected drops)",
        "device": "cpu", "threads": args.threads,
        "torch_version": torch.__version__,
        "geometry": {**MOE_SHAPE, "note": "reduced d_model 64; identical MoE dispatch shape to readiness draft"},
        "seeds": list(seeds), "ns": list(ns), "capacity_factors": list(CAPS),
        "modes": list(MODES), "pad_id": PAD_ID,
        "observed_readiness_r128": list(OBSERVED_R128),
        "observed_readiness_r192": list(OBSERVED_R192),
        "readiness_shape": {"n": 192, "capacity": capacity(192, 2.0), "experts": E,
                            "top_k": K, "capacity_factor": 2.0,
                            "routed_calls_per_forward": 10},
        "readiness_q_fit": [q_for_observed(192, 2.0, o) for o in OBSERVED_R128],
        "analytic": analytic_table(),
        "zeroed_router_parity": zeroed,
        "cells": cells,
        "reconciliation_rule": "mean of per-call (sum_e (X_e-C)_+)/n must equal last_stats expert_drop_frac within 1e-6",
        "not_a_quality_comparison": True,
        "physical_n64": False,
        "elapsed_s": round(time.monotonic() - started, 2),
    }
    with (args.out / "probe_results_v1.json").open("x") as fh:
        json.dump(doc, fh, indent=2, sort_keys=True, allow_nan=False)
        fh.write("\n")
    print("DONE", args.out, "elapsed_s", doc["elapsed_s"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
