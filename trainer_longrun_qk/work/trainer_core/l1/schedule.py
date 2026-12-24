"""Exact learning-rate schedules recorded in an L1 run identity.

Ordinary runs carry no schedule and keep the historical warmup formula inside
``distributed.ranked_step`` unchanged. A recipe fork records its arm schedule in
the run identity, so a resume can never silently change the decay.
"""
import math

KINDS = ("constant", "cosine", "wsd")
_KEYS = {"kind", "lr", "lr_final", "start_step", "updates", "end_step", "warmup"}


def normalize(spec):
    """Return the canonical schedule object stored in the run identity."""
    if not isinstance(spec, dict):
        raise ValueError("schedule must be an object")
    unknown = set(spec) - _KEYS
    if unknown:
        raise ValueError(f"unknown schedule keys: {sorted(unknown)}")
    kind = spec.get("kind")
    if kind not in KINDS:
        raise ValueError("schedule kind must be constant, cosine or wsd")
    lr = spec.get("lr")
    if (not isinstance(lr, (int, float)) or isinstance(lr, bool)
            or not math.isfinite(lr) or lr <= 0):
        raise ValueError("schedule lr must be a positive finite number")
    start = spec.get("start_step")
    updates = spec.get("updates")
    if not isinstance(start, int) or isinstance(start, bool) or start < 1:
        raise ValueError("schedule start_step must be a positive integer")
    if not isinstance(updates, int) or isinstance(updates, bool) or updates < 1:
        raise ValueError("schedule updates must be a positive integer")
    end = start + updates - 1
    if "end_step" in spec and spec["end_step"] != end:
        raise ValueError("schedule end_step disagrees with start_step + updates - 1")
    out = {"kind": kind, "lr": float(lr), "start_step": start,
           "updates": updates, "end_step": end}
    warm = spec.get("warmup", 0)
    if not isinstance(warm, int) or isinstance(warm, bool) or warm < 0 or warm >= updates:
        raise ValueError("schedule warmup must be an integer in [0, updates)")
    if warm:
        out["warmup"] = warm  # linear 1/warmup .. 1 of lr over the first warmup updates, then the schedule proper
    if kind in ("cosine", "wsd"):
        final = spec.get("lr_final")
        if (not isinstance(final, (int, float)) or isinstance(final, bool)
                or not math.isfinite(final) or final < 0 or final > lr):
            raise ValueError(f"{kind} schedule needs 0 <= lr_final <= lr")
        out["lr_final"] = float(final)
    elif "lr_final" in spec:
        raise ValueError("constant schedule must not set lr_final")
    return out


def learning_rate(schedule, step):
    """Return the exact LR for the absolute update ``step`` being applied.

    The first fresh update (``start_step``) uses ``lr`` exactly. A cosine arm
    reaches ``lr_final`` exactly on its last update, so the endpoints match the
    approved arm definition rather than floating-point values just inside it.
    """
    if schedule is None:
        return None
    if not isinstance(step, int) or isinstance(step, bool) or step < 1:
        raise ValueError("step must be a positive integer")
    start, updates = schedule["start_step"], schedule["updates"]
    fresh = step - start + 1
    if fresh < 1:
        raise ValueError(f"schedule starts at step {start}, got {step}")
    if fresh > updates:
        return schedule.get("lr_final", schedule["lr"])
    total_updates = updates
    warm = schedule.get("warmup", 0)
    if fresh <= warm:
        return schedule["lr"] * fresh / warm
    fresh, updates = fresh - warm, updates - warm
    if schedule["kind"] == "constant":
        return schedule["lr"]
    if fresh == 1:
        return schedule["lr"]
    if fresh == updates or updates == 1:
        return schedule["lr_final"]
    if schedule["kind"] == "wsd":
        hold = (total_updates * 9) // 10
        current = fresh + warm
        if current <= hold:
            return schedule["lr"]
        t = (current - hold) / (total_updates - hold)
        return schedule["lr_final"] + (schedule["lr"] - schedule["lr_final"]) * (1.0 - t)
    t = (fresh - 1) / (updates - 1)
    return schedule["lr_final"] + (schedule["lr"] - schedule["lr_final"]) * 0.5 * (
        1.0 + math.cos(math.pi * t))
