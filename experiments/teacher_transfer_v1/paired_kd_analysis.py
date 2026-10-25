#!/usr/bin/env python3
"""Frozen, CPU-only, per-document paired-seed arm analysis.

All scores are bits per original UTF-8 byte, lower is better. Positive gain
means control BPB minus candidate-arm BPB. No training or evaluation is run here.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np


def canonical_bytes(value: object) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode()


def load_frozen(path: Path, expected_sha: str) -> dict:
    cfg = json.loads(path.read_text())
    actual = hashlib.sha256(canonical_bytes(cfg)).hexdigest()
    if len(expected_sha) != 64 or actual != expected_sha.lower():
        raise ValueError(f"CONFIG HASH MISMATCH: expected {expected_sha}, got {actual}; do not re-freeze after unblinding")
    validate_config(cfg)
    return cfg


def _validate_sha(value: object, field: str) -> None:
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError(f"{field}: expected lowercase SHA256 hex")


def validate_config(cfg: dict) -> None:
    required = ("trial_id", "score_panel_sha256", "train_manifest_sha256",
                "student_arch_sha256", "student_tokenizer_sha256",
                "optimizer_schedule_sha256", "scorer_policy_sha256",
                "control", "kd_arms", "seeds", "min_gain_bpb",
                "bootstrap_seed", "bootstrap_draws", "families", "looks",
                "confirmatory_contrasts")
    if any(k not in cfg for k in required):
        raise ValueError(f"config missing keys: {sorted(set(required) - set(cfg))}")
    for field in ("score_panel_sha256", "train_manifest_sha256",
                  "student_arch_sha256", "student_tokenizer_sha256",
                  "optimizer_schedule_sha256", "scorer_policy_sha256"):
        _validate_sha(cfg[field], field)
    if not isinstance(cfg["seeds"], list) or len(set(cfg["seeds"])) != len(cfg["seeds"]):
        raise ValueError("ordered seeds must be unique")
    if len(cfg["seeds"]) < 8 or not all(type(s) is int for s in cfg["seeds"]):
        raise ValueError("freeze >=8 unique integer seeds in advance")
    if not cfg["kd_arms"] or len(set(cfg["kd_arms"])) != len(cfg["kd_arms"]):
        raise ValueError("candidate arms must be nonempty and unique")
    if cfg["control"] in cfg["kd_arms"]:
        raise ValueError("control duplicated in candidate arms")
    # These are receipt identities that must match within each paired seed.
    # The default preserves the original CE/KD contract. CE-vs-CE recipe or
    # architecture contrasts may deliberately choose a different pairing set.
    identity_fields = cfg.get("paired_identity_fields", ["init_weights_sha256", "training_stream_sha256"])
    allowed_identity_fields = {"init_weights_sha256", "training_stream_sha256"}
    if (not isinstance(identity_fields, list) or
            any(not isinstance(field, str) for field in identity_fields) or
            len(identity_fields) != len(set(identity_fields)) or
            any(field not in allowed_identity_fields for field in identity_fields)):
        raise ValueError("paired_identity_fields must be a unique list of supported receipt fields")
    if type(cfg["min_gain_bpb"]) not in (int, float) or not 0 < cfg["min_gain_bpb"] < 1:
        raise ValueError("minimum gain must be a numeric BPB threshold strictly between 0 and 1")
    if type(cfg["bootstrap_draws"]) is not int or cfg["bootstrap_draws"] < 100:
        raise ValueError("bootstrap_draws must be an integer >= 100")
    if type(cfg["bootstrap_seed"]) is not int or not 0 <= cfg["bootstrap_seed"] <= 2**63-1:
        raise ValueError("bootstrap_seed must be a nonnegative integer <= 2**63-1")
    looks = cfg["looks"]
    if [l["n_seeds"] for l in looks] != [3, 5, 8]:
        raise ValueError("only preregistered 3/5/8 looks permitted")
    # This trial uses the declared 3/5/8 seed spending, not an arbitrary
    # redistribution of 0.05 after seeing a favorable intermediate look.
    expected_alpha = (0.0, 0.03125, 0.01875)
    if any(not isinstance(l["alpha"], (int, float)) or
           not math.isfinite(l["alpha"]) or
           abs(l["alpha"] - allowed) > 1e-12
           for l, allowed in zip(looks, expected_alpha)):
        raise ValueError("alpha spending MUST be 0/0.03125/0.01875 for the frozen 3/5/8 trial")
    if set(cfg["families"]) != {"equal_step", "equal_gpu_hour"}:
        raise ValueError("must register both causal and economic experiment families")
    tolerance = cfg["families"]["equal_gpu_hour"]["relative_budget_tolerance"]
    if type(tolerance) not in (int, float) or not math.isfinite(tolerance) or not 0 <= tolerance <= 0.25:
        raise ValueError("invalid hour budget matching tolerance")
    contrasts = cfg["confirmatory_contrasts"]
    if not contrasts or any(c["family"] != "equal_step" or c["arm"] not in cfg["kd_arms"] for c in contrasts):
        raise ValueError("invalid confirmatory contrast")
    if len({(c["family"], c["arm"]) for c in contrasts}) != len(contrasts):
        raise ValueError("duplicate confirmatory contrast")
    weights = [c["alpha_weight"] for c in contrasts]
    if any(type(weight) not in (int, float) or
           not math.isfinite(weight) or weight <= 0 for weight in weights):
        raise ValueError("confirmatory alpha weights must be finite and strictly positive")
    if abs(sum(weights) - 1) > 1e-12:
        raise ValueError("confirmatory alpha weights must sum to 1")


def _finite_nonnegative(x: object, field: str) -> float:
    # Reject coercions: "0.0" and True are not measured GPU-hour receipts.
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise ValueError(f"{field} must be a finite, non-negative numeric receipt")
    try:
        value = float(x)
    except OverflowError as exc:
        raise ValueError(f"{field} must be a finite, non-negative numeric receipt") from exc
    if not math.isfinite(value) or value < 0:
        raise ValueError(f"{field} must be a finite, non-negative numeric receipt")
    return value


def _validate_rows(cfg: dict, data: dict) -> tuple[dict, list]:
    if data.get("trial_id") != cfg["trial_id"] or data.get("score_panel_sha256") != cfg["score_panel_sha256"] or data.get("train_manifest_sha256") != cfg["train_manifest_sha256"]:
        raise ValueError("dataset/training manifest identity differs from frozen config")
    runs = data["runs"]
    arms = [cfg["control"], *cfg["kd_arms"]]
    index = {}
    # No opportunistic seed selection or incomplete pairs; each family must have exactly the same prefix.
    for row in runs:
        if type(row.get("seed")) is not int:
            raise ValueError("run seed must be an integer from frozen preregistration")
        key = (row["family"], row["arm"], row["seed"])
        if key in index:
            raise ValueError(f"duplicate arm/seed/family {key}")
        if row["family"] not in cfg["families"] or row["arm"] not in arms or row["seed"] not in cfg["seeds"]:
            raise ValueError(f"unregistered run {key}")
        for name in ("train_gpu_hours", "eval_gpu_hours", "other_gpu_hours", "cache_gpu_hours"):
            _finite_nonnegative(row[name], name)
        for field in ("student_arch_sha256", "student_tokenizer_sha256",
                      "optimizer_schedule_sha256", "scorer_policy_sha256"):
            _validate_sha(row.get(field), field)
            if row[field] != cfg[field]:
                raise ValueError(f"{field} differs from frozen trial configuration")
        for field in ("init_weights_sha256", "training_stream_sha256"):
            _validate_sha(row.get(field), field)
        if type(row["train_steps"]) is not int or row["train_steps"] <= 0:
            raise ValueError("positive integer training steps required")
        cache_id = row.get("cache_id")
        if cache_id is not None and (not isinstance(cache_id, str) or not cache_id.strip()):
            raise ValueError("cache_id must be a nonblank string or null")
        if row["cache_gpu_hours"] > 0 and cache_id is None:
            raise ValueError("nonzero cache cost must have stable cache ID")
        index[key] = row
    observed = set()
    for family in cfg["families"]:
        for arm in arms:
            seen = {s for f, a, s in index if f == family and a == arm}
            observed.add(tuple(sorted(seen)))
    if len(observed) != 1:
        raise ValueError("each arm and family must have identical complete seed pairs")
    seeds = [s for s in cfg["seeds"] if s in next(iter(observed))]
    if len(seeds) not in (3, 5, 8) or seeds != cfg["seeds"][:len(seeds)]:
        raise ValueError("observed seeds must be EXACT preregistered 3/5/8 prefix")
    for family in cfg["families"]:
        for seed in seeds:
            ce = index[family, cfg["control"], seed]
            for arm in cfg["kd_arms"]:
                kd = index[family, arm, seed]
                for field in cfg.get("paired_identity_fields", ["init_weights_sha256", "training_stream_sha256"]):
                    if kd[field] != ce[field]:
                        raise ValueError(f"paired seed {seed}, family {family}, arm {arm}: {field} differs from control")
            control_steps = ce["train_steps"]
            if family == "equal_step" and any(index[family, a, seed]["train_steps"] != control_steps for a in arms):
                raise ValueError("equal_step family has unmatched train_steps")
    # Never truncate fractional/string byte counts: BPB depends on exact
    # original UTF-8 byte denominators, not coerced lengths.
    for row in runs:
        for doc in row["documents"]:
            # A document ID is an exact receipt key, not something we should
            # silently coerce (e.g. integer 1 and string "1" would collide).
            for field in ("id", "domain"):
                if not isinstance(doc.get(field), str) or not doc[field].strip():
                    raise ValueError(f"document {field} must be a nonblank string")
            # Each per-document byte count enters a float64 weighted mean:
            # values > 2**53 cannot be represented exactly.
            if type(doc.get("bytes")) is not int or not 0 < doc["bytes"] <= 2**53:
                raise ValueError("original UTF-8 byte lengths must be positive exactly representable integers")
    reference = index[next(iter(cfg["families"])), cfg["control"], seeds[0]]["documents"]
    ref = [(d["id"], d["domain"], d["bytes"]) for d in reference]
    if not ref or len({x[0] for x in ref}) != len(ref):
        raise ValueError("document ids must be unique")
    ref = sorted(ref)
    for row in runs:
        actual = sorted((d["id"], d["domain"], d["bytes"]) for d in row["documents"])
        if actual != ref:
            raise ValueError("document IDs, strata, and original-byte lengths MUST align across every arm/seed/family")
        for doc in row["documents"]:
            _finite_nonnegative(doc.get("bpb"), "document BPB")
    # Cache cost must not be double-counted, and duplicate IDs must have identical costs.
    for family in cfg["families"]:
        charges = {}
        for arm in arms:
            for seed in seeds:
                row = index[family, arm, seed]
                key = (arm, row.get("cache_id"))
                if key[1] is not None:
                    old = charges.setdefault(key, row["cache_gpu_hours"])
                    if abs(old - row["cache_gpu_hours"]) > 1e-10:
                        raise ValueError("inconsistent cached GPU-hours for a repeated cache ID")
    return index, seeds


def paired_permutation(seed_gains: np.ndarray, threshold: float) -> float:
    """Exact one-sided paired sign-flip p for H0 gain<=threshold.

    Conditional on the fixed document panel and symmetric seed-level errors.
    """
    centered = np.asarray(seed_gains, dtype=float) - threshold
    observed = centered.mean()
    signs = np.array(list(itertools.product((-1., 1.), repeat=len(centered))))
    null_means = (signs * centered).mean(axis=1)
    return float(np.mean(null_means >= observed - 1e-12))


def nested_bootstrap(diff: np.ndarray, weights: np.ndarray, domains: list[str],
                     draws: int, seed: int) -> np.ndarray:
    """Crossed bootstrap: resample seeds, then same document IDs within strata.

    The evaluation documents are shared across training seeds. Reusing a single
    per-stratum document draw in each replicate conserves their covariance;
    independently resampling each seed's docs would overstate effective N.
    """
    rng = np.random.default_rng(seed)
    s, d = diff.shape
    if d != len(domains) or len(weights) != d:
        raise ValueError("bootstrap matrix dimensions disagree")
    groups = [np.array([i for i, v in enumerate(domains) if v == domain], dtype=int)
              for domain in sorted(set(domains))]
    out = np.empty(draws, dtype=float)
    for b in range(draws):
        seed_ix = rng.integers(s, size=s)
        doc_ix = np.concatenate([rng.choice(group, size=len(group), replace=True) for group in groups])
        sampled_weights = weights[doc_ix]
        # Use pooled original-byte BPB within each seed, then average seeds.
        # Normalize first to avoid needless overflow from multiplying a
        # finite large per-document BPB by the raw byte count.
        normalized = sampled_weights / sampled_weights.sum()
        out[b] = float(np.mean(diff[np.ix_(seed_ix, doc_ix)] @ normalized))
        if not math.isfinite(out[b]):
            raise ValueError("nonfinite crossed-bootstrap BPB aggregate")
    return out


def _hours(cfg: dict, index: dict, seeds: list, family: str) -> dict:
    totals = {}
    for arm in [cfg["control"], *cfg["kd_arms"]]:
        rows = [index[family, arm, seed] for seed in seeds]
        cache = {(r.get("cache_id")): float(r["cache_gpu_hours"]) for r in rows if r.get("cache_id") is not None}
        noncache = sum(float(r["train_gpu_hours"]) + float(r["eval_gpu_hours"]) + float(r["other_gpu_hours"]) for r in rows)
        cache_share = sum(cache.values()) / len(seeds)
        per_seed = {str(seed): float(r["train_gpu_hours"]) + float(r["eval_gpu_hours"])
                    + float(r["other_gpu_hours"]) + cache_share
                    for seed, r in zip(seeds, rows)}
        total = noncache + sum(cache.values())
        if not math.isfinite(total) or any(not math.isfinite(v) for v in per_seed.values()):
            raise ValueError(f"GPU-hour sum overflow for {family}/{arm}")
        totals[arm] = {"total_gpu_hours": total, "per_seed_gpu_hours": total / len(seeds),
                       "per_seed_allocated_gpu_hours": per_seed,
                       "cache_gpu_hours_unique": sum(cache.values()),
                       "train_steps_by_seed": [r["train_steps"] for r in rows]}
    if family == "equal_gpu_hour":
        tolerance = cfg["families"][family]["relative_budget_tolerance"]
        if type(tolerance) not in (int, float) or not math.isfinite(tolerance) or not 0 <= tolerance <= 0.25:
            raise ValueError("invalid hour budget matching tolerance")
        for arm in cfg["kd_arms"]:
            for seed in seeds:
                ce = totals[cfg["control"]]["per_seed_allocated_gpu_hours"][str(seed)]
                kd = totals[arm]["per_seed_allocated_gpu_hours"][str(seed)]
                if abs(kd-ce) > tolerance * max(kd, ce, 1e-12):
                    raise ValueError(f"equal_gpu_hour family unbalanced at seed {seed}: {arm}={kd:.6g} vs control={ce:.6g}; no interpolation")
    return totals


def analyze(cfg: dict, data: dict) -> dict:
    """Validate a full frozen trial config even for direct library callers."""
    validate_config(cfg)
    return _analyze_validated(cfg, data)


def _analyze_validated(cfg: dict, data: dict) -> dict:
    """Analyze a validated config; an internal five-seed subset is allowed."""
    index, seeds = _validate_rows(cfg, data)
    n = len(seeds)
    if n == 8:
        # Resolve the binding 5-seed stop BEFORE using any eight-seed effect
        # estimates. A passed early look makes later unblinding invalid.
        prior_cfg = dict(cfg, families={"equal_step": cfg["families"]["equal_step"]})
        prefix = set(cfg["seeds"][:5])
        subset = dict(data, runs=[r for r in data["runs"]
                                  if r["seed"] in prefix and r["family"] == "equal_step"])
        prior = _analyze_validated(prior_cfg, subset)
        if any(r["verdict"] == "PASS_STATISTICAL_ONLY"
               for fr in prior["families"].values()
               for r in fr["contrasts"].values()):
            raise ValueError("five-seed early stop already PASSED; eight-seed unblinding is prohibited")
    current = next(l for l in cfg["looks"] if l["n_seeds"] == n)
    refs = sorted(index[next(iter(cfg["families"])), cfg["control"], seeds[0]]["documents"],
                  key=lambda d: (str(d["id"]), str(d["domain"])))
    weights = np.array([float(x["bytes"]) for x in refs])
    normalized_weights = weights / weights.sum()
    domains = [str(x["domain"]) for x in refs]
    result = {"trial_id": cfg["trial_id"],
              "config_sha256": hashlib.sha256(canonical_bytes(cfg)).hexdigest(),
              "score_input_sha256": hashlib.sha256(canonical_bytes(data)).hexdigest(),
              "seeds": seeds, "n_documents": len(refs),
              "look": n, "alpha_spent_at_look": current["alpha"],
              "min_gain_bpb": cfg["min_gain_bpb"], "families": {},
              "warning": "Statistical evidence only; independent confirmation, behavior, ROM, and physical-N64 gates remain external."}
    lookup = {(c["family"], c["arm"]): c["alpha_weight"] for c in cfg["confirmatory_contrasts"]}
    for family in cfg["families"]:
        hours = _hours(cfg, index, seeds, family)
        results = {}
        for arm in cfg["kd_arms"]:
            paired = []
            for seed in seeds:
                ce = {str(x["id"]): x for x in index[family, cfg["control"], seed]["documents"]}
                kd = {str(x["id"]): x for x in index[family, arm, seed]["documents"]}
                paired.append([float(ce[str(doc["id"])]["bpb"]) - float(kd[str(doc["id"])]["bpb"]) for doc in refs])
            diff = np.asarray(paired, dtype=float)
            with np.errstate(over="ignore", invalid="ignore"):
                seed_gains = diff @ normalized_weights
            if not np.all(np.isfinite(seed_gains)):
                raise ValueError("nonfinite aggregated paired BPB; check original-byte weights and scores")
            mean = float(seed_gains.mean())
            rng_seed = int(cfg["bootstrap_seed"]) + int(hashlib.sha256(f"{family}/{arm}/{n}".encode()).hexdigest()[:8], 16)
            boot = nested_bootstrap(diff, weights, domains, int(cfg["bootstrap_draws"]), rng_seed)
            interval = [float(x) for x in np.quantile(boot, [0.025, 0.975])]
            by_domain = {}
            for domain in sorted(set(domains)):
                ix = np.asarray([j for j, label in enumerate(domains) if label == domain], dtype=int)
                seed_domain = diff[:, ix] @ (weights[ix] / weights[ix].sum())
                if not np.all(np.isfinite(seed_domain)):
                    raise ValueError(f"nonfinite domain BPB aggregate for {domain}")
                tag = f"{family}/{arm}/{n}/domain/{domain}"
                domain_rng_seed = int(cfg["bootstrap_seed"]) + int(hashlib.sha256(tag.encode()).hexdigest()[:8], 16)
                dom_boot = nested_bootstrap(diff[:, ix], weights[ix], [domain] * len(ix),
                                            int(cfg["bootstrap_draws"]), domain_rng_seed)
                by_domain[domain] = {
                    "documents": int(len(ix)),
                    "original_utf8_bytes": int(weights[ix].sum()),
                    "mean_gain_bpb": float(seed_domain.mean()),
                    "seed_gains_bpb": list(map(float, seed_domain)),
                    "descriptive_95pct_bootstrap_ci": list(map(float, np.quantile(dom_boot, [0.025, 0.975]))),
                    "verdict": "DESCRIPTIVE_NO_DECISION",
                }
            alpha_weight = lookup.get((family, arm))
            alpha = current["alpha"] * alpha_weight if alpha_weight is not None else 0.0
            p = paired_permutation(seed_gains, cfg["min_gain_bpb"])
            lower = float(np.quantile(boot, alpha)) if alpha > 0 else None
            # The three-seed look spends no alpha. Unregistered contrasts are descriptive.
            pass_now = bool(alpha > 0 and p <= alpha and lower > cfg["min_gain_bpb"])
            hour_difference = hours[arm]["total_gpu_hours"] - hours[cfg["control"]]["total_gpu_hours"]
            results[arm] = {"mean_gain_bpb": mean, "seed_gains_bpb": list(map(float, seed_gains)),
                            "descriptive_95pct_bootstrap_ci": interval,
                            "by_domain_descriptive": by_domain,
                            "permutation_p_vs_min_gain": p,
                            "alpha_allocated": alpha, "one_sided_lower_bound": lower,
                            "verdict": ("PASS_STATISTICAL_ONLY" if pass_now else
                                        "PILOT_NO_DECISION" if n == 3 else
                                        "EXPLORATORY_NO_DECISION" if alpha_weight is None else
                                        "INCONCLUSIVE"),
                            "gpu_hour_difference_vs_control": hour_difference,
                            "gpu_hour_difference_vs_ce": hour_difference}
        # Candidate-vs-candidate is always descriptive in v1. No extra alpha
        # allocation or post-pilot winner selection is concealed here.
        pairwise = {}
        for first, second in itertools.combinations(cfg["kd_arms"], 2):
            differences = []
            for seed in seeds:
                a = {str(d["id"]): d for d in index[family, first, seed]["documents"]}
                b = {str(d["id"]): d for d in index[family, second, seed]["documents"]}
                differences.append([float(a[str(d["id"])]["bpb"]) -
                                    float(b[str(d["id"])]["bpb"]) for d in refs])
            mat = np.asarray(differences, dtype=float)
            with np.errstate(over="ignore", invalid="ignore"):
                by_seed = mat @ normalized_weights
            if not np.all(np.isfinite(by_seed)):
                raise ValueError("nonfinite aggregated KD-to-KD BPB")
            tag = f"{family}/{first}/{second}/{n}"
            rng_seed = int(cfg["bootstrap_seed"]) + int(hashlib.sha256(tag.encode()).hexdigest()[:8], 16)
            draws = nested_bootstrap(mat, weights, domains, int(cfg["bootstrap_draws"]), rng_seed)
            pairwise[f"{first}__vs__{second}"] = {
                "orientation": f"positive means {second} has lower BPB",
                "mean_bpb_difference": float(by_seed.mean()),
                "descriptive_95pct_bootstrap_ci": list(map(float, np.quantile(draws, [0.025, 0.975]))),
                "verdict": "EXPLORATORY_NO_DECISION"}
        result["families"][family] = {"gpu_hours": hours, "contrasts": results,
                                      "candidate_pairwise_exploratory": pairwise,
                                      # Kept for readers of existing CE/KD result receipts.
                                      "kd_pairwise_exploratory": pairwise}
    return result


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--expected-config-sha256", required=True, help="pinned digest fixed BEFORE viewing outcomes")
    ap.add_argument("--scores", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.output.resolve() in (args.config.resolve(), args.scores.resolve()):
        ap.error("output must differ from the frozen configuration and score inputs")
    if args.output.exists():
        ap.error("output already exists; refusing to overwrite a prior unblinded analysis")
    cfg = load_frozen(args.config, args.expected_config_sha256)
    result = analyze(cfg, json.loads(args.scores.read_text()))
    # 'x' is create-only; fail instead of replacing another result from an
    # earlier preregistered look or accidentally destroying provenance.
    with args.output.open("x", encoding="utf8") as handle:
        handle.write(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(f"wrote {args.output}, seeds={result['seeds']}")


if __name__ == "__main__":
    main()
