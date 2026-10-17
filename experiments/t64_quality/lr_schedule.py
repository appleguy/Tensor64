"""Training learning-rate curves kept independent of model/runtime imports."""

from __future__ import annotations

import math


def lr_at(step: int, total: int, warmup: int, peak: float, floor: float,
          schedule: str = "cosine", wsd_cooldown_frac: float = 0.10) -> float:
    """Return the learning rate at ``step`` for historical cosine or WSD."""
    if schedule not in ("cosine", "wsd"):
        raise ValueError(f"unknown LR schedule: {schedule}")
    if schedule == "wsd" and (not math.isfinite(wsd_cooldown_frac) or not 0.0 < wsd_cooldown_frac <= 1.0):
        raise ValueError("wsd_cooldown_frac must be in (0, 1]")
    if step < warmup:
        return peak * (step + 1) / warmup
    if schedule == "cosine":
        # Keep the historical path and operation order unchanged for existing jobs.
        p = (step - warmup) / max(1, total - warmup)
        return floor + 0.5 * (peak - floor) * (1 + math.cos(math.pi * p))
    cooldown_steps = max(1, math.ceil(total * wsd_cooldown_frac))
    cooldown_start = max(warmup, total - cooldown_steps)
    progress = min(1.0, max(0.0, (step - cooldown_start) / max(1, total - cooldown_start)))
    return peak + (floor - peak) * progress
