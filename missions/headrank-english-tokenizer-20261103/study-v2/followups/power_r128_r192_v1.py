#!/usr/bin/env python3
"""SCO-638 power estimate for the matched r128 vs r192 untied-head CE comparison.

Evidence class: ANALYTIC (arithmetic + a Gaussian Monte Carlo check). No model is
trained, loaded or scored here; nothing is launched. Pure stdlib so the arithmetic
is reproducible without numpy.

Cited inputs (file:line in the canonical Tensor64 checkout):

  V1  experiments/teacher_transfer_v1/SCO339_PAIRED_CE_KD_GATE_20261101.md:14
      499 ordered documents, 2,588,362 UTF-8 bytes, 655,762 targets.
  V2  SCO339_PAIRED_CE_KD_GATE_20261101.md:20
      KD minus CE = -0.000753386338 BPB.
  V3  SCO339_PAIRED_CE_KD_GATE_20261101.md:21
      95% paired bootstrap percentile interval [-0.001920452412, +0.000414909978].
  V4  SCO339_PAIRED_CE_KD_GATE_20261101.md:16
      10,000 paired document-bootstrap samples, seed 20261101.
  V5  SCO339_PAIRED_CE_KD_GATE_20261101.md:22
      89.94% of bootstrap draws had KD BPB lower than CE (second, independent
      estimator of the same standard error).

Between-seed proxies (not this comparison's measured variance):

  S1  experiments/teacher_transfer_v1/PAIRED_KD_ANALYSIS_README.md:40
      one same-recipe training-seed pair, fixed val 0.00036 BPB and G1 0.01026 BPB;
      rough two-sample sd = |difference| / sqrt(2) -> 0.00025 and 0.00725 BPB.
  S2  experiments/teacher_transfer_v1/paired_kd_power.py:124-127
      illustrative sigma_seed = 0.008 and adverse 0.020 BPB (explicitly assumptions).

Design constants:

  D1  two-sided alpha = 0.05 -> z = 1.959963985  (matches the 95% interval in V3)
  D2  target power = 0.80      -> z = 0.841621234

Run:
  uv run --offline --no-project python -B \
    missions/headrank-english-tokenizer-20261103/study-v2/followups/power_r128_r192_v1.py \
    --out /ABSOLUTE/NEW/PRIVATE/POWER_JSON
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from datetime import datetime, timezone
from pathlib import Path

# ---- cited inputs ---------------------------------------------------------
N_DOCS = 499                 # V1
DELTA_HAT = -0.000753386338  # V2  BPB(KD) - BPB(CE)
CI_LOW = -0.001920452412     # V3
CI_HIGH = 0.000414909978     # V3
BOOT_DRAWS = 10000           # V4
BOOT_SEED = 20261101         # V4
LOWER_FRACTION = 0.8994      # V5

SEED_PROXIES = {             # S1 / S2
    "fixed_val_pair_0.00025": 0.00025,
    "g1_pair_0.00725": 0.00725,
    "illustrative_0.008": 0.008,
    "adverse_0.020": 0.020,
}
Z_ALPHA = 1.959963985        # D1
Z_POWER = 0.841621234        # D2
TARGETS = (0.005, 0.010)


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def norm_ppf(p: float) -> float:
    """Inverse standard normal CDF via bisection (no scipy)."""
    lo, hi = -10.0, 10.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if norm_cdf(mid) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--mc-trials", type=int, default=20000)
    args = ap.parse_args()
    if args.out.exists():
        raise SystemExit(f"refusing to overwrite existing output: {args.out}")

    # ---- 1. per-document paired SD from the SCO-339 interval --------------
    half_low = DELTA_HAT - CI_LOW        # distance from estimate to lower bound
    half_high = CI_HIGH - DELTA_HAT      # distance from estimate to upper bound
    se_low = half_low / Z_ALPHA
    se_high = half_high / Z_ALPHA
    se_boot = max(se_low, se_high)       # conservative: larger half-width
    sd_doc = se_boot * math.sqrt(N_DOCS)

    # ---- 2. independent cross-check from the bootstrap fraction (V5) ------
    z_from_fraction = norm_ppf(LOWER_FRACTION)
    se_fraction = abs(DELTA_HAT) / z_from_fraction
    sd_doc_fraction = se_fraction * math.sqrt(N_DOCS)
    cross_check_ratio = sd_doc / sd_doc_fraction

    # ---- 3. power factor ---------------------------------------------------
    power_factor = (Z_ALPHA + Z_POWER) ** 2

    def docs_only(delta: float) -> int:
        """Documents needed if between-seed variance were zero (K -> inf)."""
        return math.ceil(power_factor * sd_doc ** 2 / delta ** 2)

    def seeds_only(delta: float, sigma_seed: float) -> int:
        """Seeds needed if held-out documents were free (D -> inf)."""
        return max(1, math.ceil(power_factor * sigma_seed ** 2 / delta ** 2))

    def docs_needed(delta: float, seeds: int, sigma_seed: float):
        """Documents needed for K seeds; None when the seed term alone blocks power.

        Requirement: sigma_seed^2/K + sd_doc^2/(K*D) <= delta^2 / power_factor
        """
        allowance = seeds * delta ** 2 / power_factor - sigma_seed ** 2
        if allowance <= 0.0:
            return None
        return math.ceil(sd_doc ** 2 / allowance)

    def achieved_power(delta: float, seeds: int, docs: int, sigma_seed: float) -> float:
        var = sigma_seed ** 2 / seeds + sd_doc ** 2 / (seeds * docs)
        se = math.sqrt(var)
        z_obs = delta / se
        return norm_cdf(z_obs - Z_ALPHA) + norm_cdf(-z_obs - Z_ALPHA)

    doc_table = {
        f"{d:.3f}": {"documents": docs_only(d)}
        for d in TARGETS
    }
    seed_table = {}
    for name, sigma in SEED_PROXIES.items():
        seed_table[name] = {f"{d:.3f}": seeds_only(d, sigma) for d in TARGETS}

    combined = []
    for delta in TARGETS:
        for seeds in (3, 5, 8):
            for name, sigma in SEED_PROXIES.items():
                need = docs_needed(delta, seeds, sigma)
                combined.append({
                    "delta_bpb": delta, "seeds": seeds,
                    "seed_sd_proxy": name, "seed_sd_bpb": sigma,
                    "documents": need,
                    "infeasible_at_any_document_count": need is None,
                })

    # ---- 4. recommended design --------------------------------------------
    # Threshold 0.010: the proposed absolute margin at QUALIFICATION_GATES.md:56.
    # Seeds 8: the proposed confirmation look at lightning16k_freeze_packet_draft_v1.md:93.
    # Documents 499: the existing Stage A panel size at V1, so the document term is
    # negligible and domain coverage matches an already-registered panel.
    rec_delta = 0.010
    rec_seeds = 8
    rec_docs = N_DOCS
    rec = {
        "delta_bpb": rec_delta,
        "seeds": rec_seeds,
        "documents": rec_docs,
        "seed_sd_assumed_bpb": SEED_PROXIES["illustrative_0.008"],
        "documents_needed_at_that_seed_sd": docs_needed(rec_delta, rec_seeds,
                                                        SEED_PROXIES["illustrative_0.008"]),
        "analytic_power": achieved_power(rec_delta, rec_seeds, rec_docs,
                                         SEED_PROXIES["illustrative_0.008"]),
        "analytic_power_at_0.005": achieved_power(0.005, rec_seeds, rec_docs,
                                                  SEED_PROXIES["illustrative_0.008"]),
    }
    three_seed_power = {
        "delta_bpb": rec_delta,
        "seeds": 3,
        "documents": rec_docs,
        "analytic_power": achieved_power(rec_delta, 3, rec_docs,
                                         SEED_PROXIES["illustrative_0.008"]),
    }

    # ---- 5. Monte Carlo check of the recommended design -------------------
    # Sign convention: delta is the signed true paired mean under the alternative,
    # positive meaning r192 attains the lower BPB. A two-sided test rejects at
    # |draw| > z*se; the rejection is in the predicted direction when draw > z*se.
    rng = random.Random(BOOT_SEED)
    sigma = SEED_PROXIES["illustrative_0.008"]
    var_rec = sigma ** 2 / rec_seeds + sd_doc ** 2 / (rec_seeds * rec_docs)
    se_rec = math.sqrt(var_rec)
    rejects = correct = 0
    for _ in range(args.mc_trials):
        draw = sum(rng.gauss(0.0, sigma) for _ in range(rec_seeds)) / rec_seeds
        draw += sum(rng.gauss(0.0, sd_doc / math.sqrt(rec_docs))
                    for _ in range(rec_seeds)) / rec_seeds
        draw += rec_delta
        if abs(draw) > Z_ALPHA * se_rec:
            rejects += 1
            if draw > 0.0:
                correct += 1
    mc = {
        "trials": args.mc_trials,
        "rejection_rate": rejects / args.mc_trials,
        "correct_direction_rate": correct / args.mc_trials,
        "note": ("Normal seed effect; documents paired across seeds and fixed for "
                 "this check. Not an exact sign-flip test."),
    }

    receipt = {
        "issue": "SCO-638",
        "evidence_class": "ANALYTIC",
        "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sign_convention": ("delta_bpb is the magnitude of the held-out BPB difference "
                            "the design must detect; Monte Carlo treats it as a signed "
                            "paired mean, positive = r192 lower BPB (better)."),
        "formula": {
            "power_factor": "(z_alpha + z_power)^2",
            "sd_doc": "max(half_width_low, half_width_high) / z_alpha * sqrt(n_docs)",
            "docs_only": "ceil(power_factor * sd_doc^2 / delta^2)",
            "seeds_only": "max(1, ceil(power_factor * sigma_seed^2 / delta^2))",
            "docs_needed": ("ceil(sd_doc^2 / (K*delta^2/power_factor - sigma_seed^2)); "
                            "no document count suffices when that denominator <= 0"),
            "achieved_power": ("Phi(delta/se - z_alpha) + Phi(-delta/se - z_alpha) with "
                               "se^2 = sigma_seed^2/K + sd_doc^2/(K*D)"),
        },
        "inputs": {
            "n_docs": {"value": N_DOCS, "source": "SCO339_PAIRED_CE_KD_GATE_20261101.md:14"},
            "delta_hat_bpb": {"value": DELTA_HAT, "source": "SCO339_PAIRED_CE_KD_GATE_20261101.md:20"},
            "ci_low": {"value": CI_LOW, "source": "SCO339_PAIRED_CE_KD_GATE_20261101.md:21"},
            "ci_high": {"value": CI_HIGH, "source": "SCO339_PAIRED_CE_KD_GATE_20261101.md:21"},
            "bootstrap_draws": {"value": BOOT_DRAWS, "source": "SCO339_PAIRED_CE_KD_GATE_20261101.md:16"},
            "bootstrap_seed": {"value": BOOT_SEED, "source": "SCO339_PAIRED_CE_KD_GATE_20261101.md:16"},
            "lower_fraction": {"value": LOWER_FRACTION, "source": "SCO339_PAIRED_CE_KD_GATE_20261101.md:22"},
            "z_alpha_0.05_two_sided": Z_ALPHA,
            "z_power_0.80": Z_POWER,
        },
        "sd_derivation": {
            "half_width_low": half_low,
            "half_width_high": half_high,
            "se_from_lower_half_width": se_low,
            "se_from_upper_half_width": se_high,
            "se_used": se_boot,
            "sqrt_n_docs": math.sqrt(N_DOCS),
            "sd_doc_bpb": sd_doc,
            "cross_check": {
                "z_from_lower_fraction": z_from_fraction,
                "se_from_fraction": se_fraction,
                "sd_doc_bpb_from_fraction": sd_doc_fraction,
                "ratio_interval_over_fraction": cross_check_ratio,
            },
        },
        "power_factor": power_factor,
        "documents_only": doc_table,
        "seeds_only": seed_table,
        "combined": combined,
        "recommended_design": rec,
        "recommended_se_at_0.010": se_rec,
        "three_seed_power": three_seed_power,
        "monte_carlo": mc,
        "assumptions": [
            "Per-document paired difference variance for r128 vs r192 resembles the "
            "CE vs KD paired difference in SCO-339; this is an assumption, not measured.",
            "The bootstrap percentile interval is treated as approximately symmetric "
            "normal +/- 1.96 SE of the paired mean, which the V5 cross-check supports "
            "to within about one percent.",
            "Between-seed values are external proxies (S1, S2), not this comparison's "
            "measured seed variance.",
            "Documents are the same frozen panel for every seed (paired across seeds).",
        ],
        "not_measured": [
            "r128 vs r192 per-document paired difference variance",
            "r128 vs r192 between-seed paired difference variance",
            "held-out answer quality, stopping/role behaviour and repetition",
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    args.out.write_text(payload, encoding="utf-8")
    print(f"wrote {args.out}")
    print(f"sd_doc={sd_doc:.8f}  cross_check_ratio={cross_check_ratio:.6f}")
    print(f"documents_only={doc_table}")
    print(f"seeds_only={json.dumps(seed_table)}")
    print(f"recommended={json.dumps(rec)}")
    print(f"three_seed_power={json.dumps(three_seed_power)}")
    print(f"mc={json.dumps(mc)}")
    print("sha256:", hashlib.sha256(payload.encode()).hexdigest())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
