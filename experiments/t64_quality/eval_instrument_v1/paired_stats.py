#!/usr/bin/env python3
"""Paired bootstrap + seed-noise acceptance rule over nll_dump.py item files.

Acceptance rule (survey 2026-10-19 section c): a candidate-vs-baseline delta D on metric M counts only if
  (1) the 95% paired bootstrap CI of (candidate - baseline_run) excludes 0 in the direction of D for EVERY baseline
      run, and
  (2) |D| > 3 x SD, where SD is the sample SD (ddof=1) of M across the k baseline runs (same recipe, different seeds)
      and D = M(candidate) - mean_k M(baseline).
With one baseline run only (1) can be evaluated. Metrics: bpb, nll_tok, span_bpb, span_nll_tok (lower is better);
acc, acc_raw, margin (higher is better; acc_raw = public sets, total rather than per-byte likelihood). Bootstrap: 10k resamples, fixed seed, resampling items jointly for both runs.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

LN2 = math.log(2.0)
# metric -> (numerator field(s), denominator field or None, scale, lower_is_better)
METRICS = {
    "bpb": ("nll", "n_bytes", 1 / LN2, True),
    "nll_tok": ("nll", "n_tokens", 1.0, True),
    "span_bpb": ("span_nll", "span_bytes", 1 / LN2, True),
    "span_nll_tok": ("span_nll", "span_tokens", 1.0, True),
    "acc": ("correct", None, 1.0, False),
    "acc_raw": ("correct_raw", None, 1.0, False),
    "margin": ("margin", None, 1.0, False),
}


def load(path: Path) -> tuple[dict, dict[str, dict]]:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    header = json.loads(lines[0])["_header"]
    rows = {}
    for l in lines[1:]:
        r = json.loads(l)
        rows[r["id"]] = r
    return header, rows


def aligned_arrays(runs: list[tuple[dict, dict]], metric: str) -> tuple[np.ndarray, np.ndarray]:
    """(num[k, n], den[k, n]) over the common sorted ids; refuses mismatched sets."""
    num_f, den_f, _, _ = METRICS[metric]
    h0, r0 = runs[0]
    ids = sorted(r0)
    for h, r in runs:
        if h["set_sha256"] != h0["set_sha256"] or set(r) != set(r0):
            raise ValueError("runs were not scored on the identical frozen set")
    num = np.array([[r[i][num_f] for i in ids] for _, r in runs], dtype=np.float64)
    den = (np.array([[r[i][den_f] for i in ids] for _, r in runs], dtype=np.float64) if den_f
           else np.ones_like(num))
    return num, den


def point(num: np.ndarray, den: np.ndarray, scale: float) -> np.ndarray:
    return scale * num.sum(axis=-1) / den.sum(axis=-1)


def paired_bootstrap(num_a, den_a, num_b, den_b, scale: float, reps: int = 10000, seed: int = 0,
                     chunk: int = 250) -> dict:
    """Delta = M(b) - M(a) with ratio-of-sums metrics; items resampled jointly. Deterministic given seed."""
    n = len(num_a)
    rng = np.random.default_rng(seed)
    deltas = np.empty(reps)
    for s in range(0, reps, chunk):
        m = min(chunk, reps - s)
        ix = rng.integers(0, n, size=(m, n))
        deltas[s:s + m] = (scale * num_b[ix].sum(1) / den_b[ix].sum(1)) - (scale * num_a[ix].sum(1) / den_a[ix].sum(1))
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    d = float(point(num_b, den_b, scale) - point(num_a, den_a, scale))
    return {"delta": d, "ci95": [float(lo), float(hi)], "excludes_zero": bool(lo > 0 or hi < 0)}


def evaluate(baselines: list[tuple[dict, dict]], candidate: tuple[dict, dict], metric: str,
             reps: int = 10000, seed: int = 0) -> dict:
    _, _, scale, lower_better = METRICS[metric]
    num, den = aligned_arrays(baselines + [candidate], metric)
    k = len(baselines)
    base_vals = point(num[:k], den[:k], scale)
    cand_val = float(point(num[k], den[k], scale))
    d = cand_val - float(base_vals.mean())
    per_run = [paired_bootstrap(num[i], den[i], num[k], den[k], scale, reps, seed) for i in range(k)]
    ci_ok = all(p["excludes_zero"] and (p["delta"] > 0) == (d > 0) and
                (p["ci95"][0] > 0 if d > 0 else p["ci95"][1] < 0) for p in per_run)
    sd = float(base_vals.std(ddof=1)) if k >= 2 else None
    sd_ok = None if sd is None else bool(abs(d) > 3 * sd)
    return {"metric": metric, "n_items": int(num.shape[1]), "lower_is_better": lower_better,
            "baseline_values": [float(v) for v in base_vals], "baseline_mean": float(base_vals.mean()),
            "baseline_sd": sd, "candidate_value": cand_val, "delta_vs_baseline_mean": d,
            "better": bool((d < 0) == lower_better) if d != 0 else None,
            "snr": None if not sd else abs(d) / sd, "paired_vs_each_baseline": per_run,
            "rule_ci_excludes_zero_all_runs": ci_ok, "rule_delta_gt_3sd": sd_ok,
            "ACCEPT": None if sd_ok is None else bool(ci_ok and sd_ok),
            "note": "ACCEPT needs >=2 baseline runs (seed spread); null = not evaluable" if k < 2 else ""}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--baseline", type=Path, nargs="+", required=True, help="items.jsonl of k runs of the baseline recipe")
    ap.add_argument("--candidate", type=Path, required=True)
    ap.add_argument("--metric", choices=sorted(METRICS), required=True)
    ap.add_argument("--reps", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    res = evaluate([load(p) for p in args.baseline], load(args.candidate), args.metric, args.reps, args.seed)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
