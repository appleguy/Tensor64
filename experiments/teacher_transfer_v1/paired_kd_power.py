#!/usr/bin/env python3
"""Monte Carlo planning for the preregistered 3/5/8 paired-seed KD analysis.

Hierarchical Gaussian sensitivity model with optional Student-t3 seed-effect stress,
NOT empirical power calibration. Shared document effects persist across seeds.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from paired_kd_analysis import canonical_bytes, load_frozen, validate_config


def _signflip_p_batch(seeds: np.ndarray, threshold: float) -> np.ndarray:
    """Vectorized exact one-sided permutation p-values (n <= 8)."""
    n = seeds.shape[1]
    bits = np.arange(2**n, dtype=np.uint16)[:, None]
    signs = np.where((bits >> np.arange(n, dtype=np.uint16)) & 1, 1.0, -1.0)
    centered = seeds - threshold
    observed = centered.mean(axis=1)
    flipped = centered @ signs.T / n
    return np.mean(flipped >= observed[:, None] - 1e-12, axis=1)


def _look_rejects(seed_values: np.ndarray, threshold: float, alpha: float,
                  shared_doc_sigma: float, unique_doc_sigma: float,
                  docs: int, rng: np.random.Generator, boot_draws: int) -> np.ndarray:
    if alpha == 0:
        return np.zeros(seed_values.shape[0], dtype=bool)
    trials, n = seed_values.shape
    pvals = _signflip_p_batch(seed_values, threshold)
    # Approximate crossed bootstrap: resample seeds, add Gaussian conditional
    # document-resampling uncertainty with variance (shared^2 + unique^2/n)/docs.
    ix = rng.integers(n, size=(trials, boot_draws, n))
    boot_seed = np.take_along_axis(seed_values[:, None, :], ix, axis=2).mean(axis=2)
    doc_noise_sd = np.sqrt((shared_doc_sigma**2 + unique_doc_sigma**2/n) / docs)
    boot = boot_seed + rng.normal(0.0, doc_noise_sd, size=boot_seed.shape)
    lower = np.quantile(boot, alpha, axis=1)
    return (pvals <= alpha) & (lower > threshold)


def simulate(cfg: dict, *, scenario: dict, trials: int, boot_draws: int, rng_seed: int,
             gains: tuple[float, ...] = (0.002, 0.005, 0.01, 0.015, 0.02),
             doc_counts: tuple[int, ...] = (1024, 2500)) -> dict:
    """Use one primary preregistered confirmatory comparison for power projection.

    True effects = gain + train-seed random effect + common-doc effect +
    seed-document interaction. Gaussian means replace materializing D docs.
    """
    # Direct API use must never bypass the frozen trial validation.
    validate_config(cfg)
    # Current power code assumes one confirmatory comparison receiving the
    # whole look alpha. It is invalid for multiple simultaneous KD arms.
    contrasts = cfg["confirmatory_contrasts"]
    if len(contrasts) != 1 or float(contrasts[0]["alpha_weight"]) != 1.0:
        raise ValueError("power model supports exactly one full-alpha confirmatory contrast; multiple arms require multiplicity-aware simulation")
    if type(trials) is not int or type(boot_draws) is not int or trials < 100 or boot_draws < 100:
        raise ValueError("increase Monte Carlo trials/bootstrap draws; integer counts required")
    if not doc_counts or any(type(d) is not int or d < 2 for d in doc_counts):
        raise ValueError("document counts must be integers >= 2")
    if not gains or any(type(g) not in (float, int) or not math.isfinite(g) for g in gains):
        raise ValueError("finite numeric gains required")
    distribution = scenario.get("seed_effect_distribution", "gaussian")
    if distribution not in ("gaussian", "student_t3"):
        raise ValueError("unknown seed_effect_distribution")
    sig_seed = float(scenario["seed_sd_bpb"])
    sig_shared = float(scenario["shared_doc_sd_bpb"])
    sig_unique = float(scenario["seed_doc_sd_bpb"])
    if any(v < 0 or not np.isfinite(v) for v in (sig_seed, sig_shared, sig_unique)):
        raise ValueError("finite nonnegative variance components required")
    rng = np.random.default_rng(rng_seed)
    threshold = float(cfg["min_gain_bpb"])
    looks = cfg["looks"]
    out = []
    for docs in doc_counts:
        if docs < 2:
            raise ValueError("document count must exceed 1")
        for gain in gains:
            if distribution == "student_t3":
                # Student-t with 3 dof has variance 3: normalize to the
                # same prescribed seed SD, exposing tail sensitivity.
                seed_effect = rng.standard_t(3, size=(trials, 8)) * (sig_seed / math.sqrt(3))
            else:
                seed_effect = rng.normal(0, sig_seed, size=(trials, 8))
            # A common held-out document sample affects every training seed.
            common = rng.normal(0, sig_shared / np.sqrt(docs), size=(trials, 1))
            unique = rng.normal(0, sig_unique / np.sqrt(docs), size=(trials, 8))
            observed = gain + seed_effect + common + unique
            prev_pass = np.zeros(trials, dtype=bool)
            for look in looks:
                n = look["n_seeds"]
                # This is a ONE-CONTRAST power simulation. With multiple
                # confirmatory contrasts, each has less alpha and lower power.
                alpha = float(look["alpha"])
                newly = _look_rejects(observed[:, :n], threshold, alpha, sig_shared,
                                      sig_unique, docs, rng, boot_draws) & ~prev_pass
                prev_pass |= newly
                count = int(prev_pass.sum())
                out.append({"gain_bpb": gain, "documents": docs, "seeds": n,
                            "cumulative_power": count / trials,
                            "monte_carlo_se": float(np.sqrt((count / trials) * (1-count/trials) / trials)),
                            "first_pass_at_this_look": float(newly.mean())})
    return {"scenario": scenario, "trials": trials, "bootstrap_draws_per_trial": boot_draws,
            "simulated_contrasts": 1, "preregistered_min_gain_bpb": threshold,
            "seed": rng_seed, "results": out}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--expected-config-sha256", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--trials", type=int, default=2000)
    p.add_argument("--bootstrap-draws", type=int, default=500)
    args = p.parse_args()
    cfg = load_frozen(args.config, args.expected_config_sha256)
    scenarios = [
        {"name": "working", "seed_sd_bpb": 0.008,
         "shared_doc_sd_bpb": 0.075, "seed_doc_sd_bpb": 0.075},
        {"name": "high_seed_noise", "seed_sd_bpb": 0.020,
         "shared_doc_sd_bpb": 0.075, "seed_doc_sd_bpb": 0.075},
    ]
    all_results = {"status": "SYNTHETIC_SENSITIVITY_NOT_MEASURED_POWER",
                   "config_sha256": hashlib.sha256(canonical_bytes(cfg)).hexdigest(),
                   "assumptions": "Normal random effects; approximate Gaussian conditional document bootstrap; "
                                  "one confirmatory contrast and the frozen .03125/.01875 alpha spending; "
                                  "real analyzer uses an exact crossed nonparametric bootstrap.",
                   "scenarios": [simulate(cfg, scenario=s, trials=args.trials, boot_draws=args.bootstrap_draws,
                                          rng_seed=int(cfg["bootstrap_seed"])+i*104729)
                                 for i, s in enumerate(scenarios)]}
    # The null is gain == practical threshold, the least favorable null
    # for false declaration of a practically meaningful effect.
    null = simulate(cfg, scenario=scenarios[0], trials=max(5000, args.trials),
                    boot_draws=args.bootstrap_draws, rng_seed=int(cfg["bootstrap_seed"])+599,
                    gains=(float(cfg["min_gain_bpb"]),), doc_counts=(1024,))
    all_results["null_at_min_gain"] = null
    if args.output.resolve() == args.config.resolve():
        p.error("output must differ from the frozen configuration")
    if args.output.exists():
        p.error("output already exists; refusing to overwrite a power receipt")
    with args.output.open("x", encoding="utf8") as f:
        f.write(json.dumps(all_results, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(f"power scenarios and null written: {args.output}")
    for scenario in all_results["scenarios"]:
        print(scenario["scenario"]["name"])
        for rec in scenario["results"]:
            if rec["gain_bpb"] in (0.005, 0.01, 0.015, 0.02):
                print(f" gain={rec['gain_bpb']:.3f} docs={rec['documents']} n={rec['seeds']}"
                      f" cumulative_power={rec['cumulative_power']:.3f} +- {1.96*rec['monte_carlo_se']:.3f}")
    print("false practical pass at null (n8 cumulative):",
          null["results"][-1]["cumulative_power"])


if __name__ == "__main__":
    main()
