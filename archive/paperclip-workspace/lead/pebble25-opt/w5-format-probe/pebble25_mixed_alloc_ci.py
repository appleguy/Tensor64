#!/usr/bin/env python3
"""Paired intervals for the mixed-allocation probe, and the efficient-frontier test.

`pebble25_mixed_alloc_probe.py` reported mean KL per policy on 96 held-out positions.
Four of those policies sit within 20% of each other in KL, and one has a *better* KL
with a *worse* top-1 count than uniform W5. Point estimates on 96 positions cannot
carry those comparisons, so this re-measures the same policies and keeps the
per-position values, then intervals them two ways:

  * position bootstrap - assumes the 96 positions are exchangeable. They are not
    (24 per prompt, and prompts differ in difficulty), so this is the optimistic end.
  * prompt-cluster bootstrap - resamples the 4 prompts with replacement, keeping each
    prompt's 24 positions together. With 4 clusters this is coarse and wide, and it is
    the one to quote.

It also answers the question the probe was actually built for, arithmetically rather
than by eye: is a mixed policy *below the chord* between the two uniform widths that
straddle its byte count? A policy on or above the chord buys nothing - uniform widths
at that size would do. Below the chord means the uniform-width curve is not the
efficient frontier.

Read-only with respect to the harness; nothing is written into the Web lane's run dir.
Host CPU only. No GPU, console, SC64, admission, ROM, timing or N64 claim.

Usage: python3 pebble25_mixed_alloc_ci.py [--out JSON] [--boot 10000]
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

WS = Path(__file__).resolve().parent
SRC = Path("/Volumes/NVM/AI_Agent_Runtime/web-runs/t64-pebble25-quality-20261121")
sys.path.insert(0, str(WS))
sys.path.insert(1, str(SRC))

import pebble25_mixed_quant as ex                              # noqa: E402
from gptq_group64 import collect_activations, quantize_gptq_group64  # noqa: E402
from pebble25_mixed_alloc_probe import (PANEL, SEARCH_IDX, REPORT_IDX, WIDTHS,  # noqa: E402
                                        N_NEW, kl_bits, greedy_decode, aligned_rows)

torch.set_num_threads(4)


def bootstrap_ci(values: np.ndarray, boot: int, rng: np.random.Generator) -> dict:
    n = len(values)
    idx = rng.integers(0, n, size=(boot, n))
    means = values[idx].mean(axis=1)
    return {"mean": float(values.mean()),
            "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
            "se": float(means.std(ddof=1))}


def cluster_ci(values: np.ndarray, clusters: list[list[int]], boot: int,
               rng: np.random.Generator) -> dict:
    k = len(clusters)
    means = np.empty(boot)
    for b in range(boot):
        pick = rng.integers(0, k, size=k)
        sel = np.concatenate([clusters[i] for i in pick])
        means[b] = values[sel].mean()
    return {"mean": float(values.mean()),
            "ci95": [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))],
            "se": float(means.std(ddof=1)),
            "clusters": k}


def chord_kl(points: list[tuple[float, float]], x: float) -> tuple[float, str]:
    """Linear interpolation between the two uniform points that straddle x bytes."""
    pts = sorted(points)
    for (b0, k0), (b1, k1) in zip(pts, pts[1:]):
        if b0 <= x <= b1:
            t = 0.0 if b1 == b0 else (x - b0) / (b1 - b0)
            return k0 + t * (k1 - k0), f"{b0/1e6:.3f}->{b1/1e6:.3f} MB at t={t:.3f}"
    lo, hi = pts[0], pts[-1]
    return float("nan"), f"outside {lo[0]/1e6:.3f}-{hi[0]/1e6:.3f} MB"


def main() -> int:
    t0 = time.monotonic()
    out_path = Path(sys.argv[sys.argv.index("--out") + 1]) if "--out" in sys.argv else None
    boot = int(sys.argv[sys.argv.index("--boot") + 1]) if "--boot" in sys.argv else 10000
    rng = np.random.default_rng(20261124)

    alloc = json.loads((WS / "PEBBLE25_MIXED_ALLOC.json").read_text())

    model, tok, cfg = ex.model_load()
    params = ex.matrices(model)
    names = list(params)
    orig = {n: p.detach().float().clone() for n, p in params.items()}
    cal = ex.teacher_cases(model, tok, ex.CALIBRATION)
    obs = collect_activations(model, cal, params)
    quant: dict[tuple[str, int], tuple] = {}
    for name, w in orig.items():
        for bits in WIDTHS:
            deq, stat, _s = quantize_gptq_group64(w, obs[name], bits, damp_pct=0.01,
                                                  return_storage=True)
            quant[(name, bits)] = (deq, stat)
    print(f"quantized ({time.monotonic() - t0:.1f} s)", flush=True)

    runs = [greedy_decode(model, tok, text, params, orig, quant, 32) for _k, text in PANEL]
    cases = [{"input_tokens": torch.tensor([r["ids"] + r["tokens"]], dtype=torch.long),
              "start_index": len(r["ids"]) - 1} for r in runs]
    fp32 = {n: 32 for n in names}
    ref = aligned_rows(model, cases, params, orig, quant, fp32)
    print(f"references built ({time.monotonic() - t0:.1f} s)", flush=True)

    report_cases = [cases[i] for i in REPORT_IDX]
    report_ref = [ref[i] for i in REPORT_IDX]
    clusters = [list(range(ci * N_NEW, (ci + 1) * N_NEW))
                for ci in range(len(REPORT_IDX))]

    # policies: the four uniform widths plus the four measured allocations
    policies: dict[str, dict[str, int]] = {
        f"uniform W{b}": {n: b for n in names} for b in (4, 5, 6, 8)}
    for p in alloc["policies"]:
        policies[f"mixed L={p['lambda']}"] = p["bits_by_matrix"]

    per_position: dict[str, np.ndarray] = {}
    per_match: dict[str, np.ndarray] = {}
    summary: dict[str, dict] = {}
    for label, pol in policies.items():
        rows = aligned_rows(model, report_cases, params, orig, quant, pol)
        kl = np.array([kl_bits(report_ref[ci][s], rows[ci][s])
                       for ci in range(len(report_cases)) for s in range(N_NEW)])
        match = np.array([int(report_ref[ci][s].argmax() == rows[ci][s].argmax())
                          for ci in range(len(report_cases)) for s in range(N_NEW)])
        per_position[label] = kl
        per_match[label] = match
        summary[label] = {
            "payload_bytes": ex.policy_bytes(orig, quant, pol),
            "mean_KL_bits": float(kl.mean()),
            "median_KL_bits": float(np.median(kl)),
            "max_KL_bits": float(kl.max()),
            "argmax_matches": int(match.sum()),
            "positions": int(len(kl)),
            "kl_position_bootstrap": bootstrap_ci(kl, boot, np.random.default_rng(1)),
            "kl_cluster_bootstrap": cluster_ci(kl, clusters, boot, np.random.default_rng(2)),
        }
        s = summary[label]
        print(f"{label:14s} {s['payload_bytes']/1e6:8.3f} MB  KL {s['mean_KL_bits']:.6g} "
              f"[{s['kl_cluster_bootstrap']['ci95'][0]:.3g},{s['kl_cluster_bootstrap']['ci95'][1]:.3g}] "
              f"top1 {s['argmax_matches']:2d}/96 ({time.monotonic() - t0:.1f} s)", flush=True)

    # guards: the four uniform means must match the probe receipt
    problems = []
    for b in (4, 5, 6, 8):
        want = alloc["uniform"]["report_96"][f"W{b}"]["mean_KL_bits"]
        got = summary[f"uniform W{b}"]["mean_KL_bits"]
        if abs(got - want) > 1e-9 * max(1.0, abs(want)):
            problems.append({"policy": f"uniform W{b}", "probe": want, "here": got})
    if problems:
        print("GUARD FAILURE:", json.dumps(problems, indent=2))
        return 1
    print("guard: all four uniform report-half means reproduce the probe receipt", flush=True)

    # paired comparisons, both directions of the relevant neighbour
    uniform_points = [(summary[f"uniform W{b}"]["payload_bytes"],
                       summary[f"uniform W{b}"]["mean_KL_bits"]) for b in (4, 5, 6, 8)]
    comparisons = []
    for label, s in summary.items():
        if not label.startswith("mixed"):
            continue
        chord, where = chord_kl(uniform_points, s["payload_bytes"])
        entry = {"policy": label, "payload_bytes": s["payload_bytes"],
                 "mean_KL_bits": s["mean_KL_bits"], "chord_KL_bits": chord,
                 "chord_between": where,
                 "below_chord": bool(np.isfinite(chord) and s["mean_KL_bits"] < chord),
                 "kl_saving_vs_chord_pct": (float((chord - s["mean_KL_bits"]) / chord * 100)
                                            if np.isfinite(chord) and chord else None)}
        # paired vs the better of the two uniform neighbours, on the same positions
        for other in ("uniform W4", "uniform W5", "uniform W6", "uniform W8"):
            d = per_position[label] - per_position[other]
            entry[f"vs_{other.replace(' ', '_')}"] = {
                "mean_delta_KL": float(d.mean()),
                "position_ci95": bootstrap_ci(d, boot, np.random.default_rng(3))["ci95"],
                "cluster_ci95": cluster_ci(d, clusters, boot, np.random.default_rng(4))["ci95"],
                "positions_better": int((d < 0).sum()),
                "dKL_bits": int(per_match[label].sum() - per_match[other].sum()),
            }
        comparisons.append(entry)

    ex.apply_variant(params, orig, quant, fp32)

    record = {
        "schema": "t64.pebble25.mixed_allocation.ci/1",
        "bead": "b-v2qma",
        "seat": "tensor64-lead",
        "classification": ("HOST-CPU paired intervals on the held-out half; no N64/RSP/PI/ROM/"
                           "timing claim"),
        "policies_source": str(WS / "PEBBLE25_MIXED_ALLOC.json"),
        "bootstrap": {"resamples": boot, "position_rng": 1, "cluster_rng": 2,
                      "note": ("cluster bootstrap resamples the 4 report prompts with all 24 of "
                               "their positions; quote it, and treat it as coarse with 4 clusters")},
        "summary": summary,
        "comparisons": comparisons,
        "wall_clock_host_cpu_s": round(time.monotonic() - t0, 3),
        "not_claimed": [
            "that these eight prompts generalise beyond themselves",
            "that KL is the accepted criterion (still the open owner question)",
            "global optimality of any allocation",
            "any hardware timing",
        ],
    }
    if out_path:
        out_path.write_text(json.dumps(record, indent=2) + "\n")
        print(f"wrote {out_path}")

    print(f"\n{'policy':14s} {'MB':>8s} {'KL':>10s} {'chord KL':>10s} {'saving':>8s} "
          f"{'between':>22s}")
    for c in comparisons:
        print(f"{c['policy']:14s} {c['payload_bytes']/1e6:8.3f} {c['mean_KL_bits']:10.6g} "
              f"{c['chord_KL_bits']:10.6g} "
              f"{(c['kl_saving_vs_chord_pct'] or 0):7.1f}% {c['chord_between']:>22s}")
    print(f"\nwall clock (host CPU): {record['wall_clock_host_cpu_s']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
