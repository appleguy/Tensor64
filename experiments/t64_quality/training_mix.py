"""Small CPU-only helpers for deterministic family-mix adjustments."""

from __future__ import annotations

import math


def apply_fact_exposure_multiplier(mix: dict[str, float], multiplier: float) -> tuple[dict[str, float], dict]:
    """Multiply the normalized ``facts`` share, preserving all other family ratios.

    The returned weights can be passed directly to DocumentMaskedSamplerV2,
    which normalizes them. ``multiplier=3`` therefore triples expected tokens
    drawn from each facts document at a fixed total token budget.
    """
    if not math.isfinite(multiplier) or multiplier <= 0:
        raise ValueError("fact_exposure_mult must be finite and positive")
    weights = {name: float(weight) for name, weight in mix.items() if float(weight) > 0}
    total = sum(weights.values())
    fact_weight = weights.get("facts", 0.0)
    other_total = total - fact_weight
    if fact_weight <= 0 or other_total <= 0:
        raise ValueError("fact exposure adjustment needs positive facts and non-facts weights")
    base_share = fact_weight / total
    target_share = base_share * multiplier
    if not 0.0 < target_share < 1.0:
        raise ValueError("fact_exposure_mult would make the facts share reach or exceed 100%")

    adjusted = dict(mix)
    adjusted["facts"] = target_share * other_total / (1.0 - target_share)
    adjusted_total = sum(float(weight) for weight in adjusted.values() if float(weight) > 0)
    before = {name: weight / total for name, weight in weights.items()}
    after = {name: float(weight) / adjusted_total
             for name, weight in adjusted.items() if float(weight) > 0}
    return adjusted, {
        "fact_exposure_mult": multiplier,
        "base_family_token_shares": before,
        "effective_family_token_shares": after,
    }
