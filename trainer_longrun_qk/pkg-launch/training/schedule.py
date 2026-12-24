"""Thin adapter over Megatron-Core 0.21 OptimizerParamScheduler for N1.

The learning-rate math is entirely Megatron's OptimizerParamScheduler. This
module only normalizes the pinned N1 schedule spec onto the scheduler's
constructor arguments, records those arguments for the run identity, and
exposes the scalar ``learning_rate`` used by the trainer loop. No Megatron
source is patched.
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

from .lineage import SCHEDULE_TAIL_STYLES, validate_schedule_tail

KINDS = ("constant", "cosine", "wsd")

# pkg0-compatible spec keys plus the recorded scheduler fields (so normalize
# is idempotent when handed an already-normalized schedule).
_SPEC_KEYS = {"kind", "lr", "lr_final", "start_step", "updates", "end_step", "warmup",
              "schedule_tail", "lr_wsd_decay_style"}
_RECORD_KEYS = {"init_lr", "max_lr", "min_lr", "lr_warmup_steps", "lr_decay_steps",
                "lr_decay_style", "start_wd", "end_wd", "wd_incr_steps", "wd_incr_style",
                "wsd_decay_steps", "scheduler"}
_KEYS = _SPEC_KEYS | _RECORD_KEYS | {"scheduler_args"}

_SCHEDULER = None
_CACHE = {}


class _ParamGroupOptimizer:
    """Minimal optimizer.param_groups carrier for the scalar LR query."""

    def __init__(self):
        self.param_groups = [{"lr": 0.0, "weight_decay": 0.0}]


def _scheduler_class():
    global _SCHEDULER
    if _SCHEDULER is not None:
        return _SCHEDULER
    try:
        from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler
    except ImportError:
        paths = [os.environ.get("T64_MCORE_SITE"),
                 "/srv/wNVM/t64/n1-stack/mcore-site-0.21.0"]
        OptimizerParamScheduler = None
        for path in paths:
            if path and Path(path).is_dir() and path not in sys.path:
                sys.path.insert(0, path)
                try:
                    from megatron.core.optimizer_param_scheduler import OptimizerParamScheduler
                    break
                except ImportError:
                    OptimizerParamScheduler = None
        if OptimizerParamScheduler is None:
            raise
    _SCHEDULER = OptimizerParamScheduler
    return _SCHEDULER


def _canonical_tail(tail, lineage=None):
    """Validate a schedule_tail against the lineage allowlist, or return None."""
    if tail is None:
        return None
    ctx = dict(lineage or {})
    ctx["schedule_tail"] = tail
    ctx.setdefault("parent_step", 0)
    validated = validate_schedule_tail(ctx)
    return validated


def _scheduler_args(schedule):
    args = {
        "init_lr": schedule["init_lr"],
        "max_lr": schedule["max_lr"],
        "min_lr": schedule["min_lr"],
        "lr_warmup_steps": schedule["lr_warmup_steps"],
        "lr_decay_steps": schedule["lr_decay_steps"],
        "lr_decay_style": schedule["lr_decay_style"],
        "start_wd": schedule["start_wd"],
        "end_wd": schedule["end_wd"],
        "wd_incr_steps": schedule["wd_incr_steps"],
        "wd_incr_style": schedule["wd_incr_style"],
        "use_checkpoint_opt_param_scheduler": False,
    }
    if schedule["kind"] == "wsd":
        args["wsd_decay_steps"] = schedule["wsd_decay_steps"]
        args["lr_wsd_decay_style"] = schedule["lr_wsd_decay_style"]
    return args


def normalize(spec, *, schedule_tail=None):
    """Validate a pinned N1 schedule spec and return the recorded scheduler args.

    The returned dictionary keeps the pkg0 canonical schedule fields and adds
    the exact Megatron-Core OptimizerParamScheduler constructor arguments.
    """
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
    warm = spec.get("warmup", 0)
    if not isinstance(warm, int) or isinstance(warm, bool) or warm < 0 or warm >= updates:
        raise ValueError("schedule warmup must be an integer in [0, updates)")
    final = None
    if kind in ("cosine", "wsd"):
        final = spec.get("lr_final")
        if (not isinstance(final, (int, float)) or isinstance(final, bool)
                or not math.isfinite(final) or final < 0 or final > lr):
            raise ValueError(f"{kind} schedule needs 0 <= lr_final <= lr")
        final = float(final)
    elif "lr_final" in spec:
        raise ValueError("constant schedule must not set lr_final")

    if kind == "constant":
        if schedule_tail is not None:
            raise ValueError("schedule_tail is only valid for a wsd schedule")
        style = "constant"
        decay_steps = updates
        min_lr = 0.0
        tail = None
        wsd_style = None
        wsd_decay_steps = None
    elif kind == "cosine":
        if schedule_tail is not None:
            raise ValueError("schedule_tail is only valid for a wsd schedule")
        style = "cosine"
        # pkg0 cosine decays from full lr on the first post-warmup update to
        # lr_final on the final update; shifting the Megatron counter after
        # warmup reproduces it exactly without new LR math.
        decay_steps = updates if (warm == updates - 1 or updates == 1) else updates - 1
        min_lr = final
        tail = None
        wsd_style = None
        wsd_decay_steps = None
    else:
        style = "WSD"
        raw_tail = schedule_tail if schedule_tail is not None else spec.get("schedule_tail")
        if raw_tail is None:
            hold = (updates * 9) // 10
            raw_tail = {"kind": "wsd-linear", "decay_start": hold,
                        "decay_updates": updates - hold}
        tail = _canonical_tail(raw_tail)
        if tail["decay_start"] < warm:
            raise ValueError("schedule_tail decay_start must be >= warmup")
        wsd_style = SCHEDULE_TAIL_STYLES[tail["kind"]]
        recorded_style = spec.get("lr_wsd_decay_style")
        if recorded_style is not None and recorded_style != wsd_style:
            raise ValueError("lr_wsd_decay_style disagrees with schedule_tail.kind")
        wsd_decay_steps = tail["decay_updates"]
        decay_steps = tail["decay_start"] + wsd_decay_steps
        min_lr = final

    out = {"kind": kind, "lr": float(lr), "start_step": start,
           "updates": updates, "end_step": end}
    if warm:
        out["warmup"] = warm
    if final is not None:
        out["lr_final"] = final
    if tail is not None:
        out["schedule_tail"] = tail
        out["lr_wsd_decay_style"] = wsd_style
        out["wsd_decay_steps"] = wsd_decay_steps
    out.update({
        "init_lr": 0.0,
        "max_lr": float(lr),
        "min_lr": min_lr,
        "start_wd": 0.0,
        "end_wd": 0.0,
        "wd_incr_steps": max(1, decay_steps),
        "wd_incr_style": "constant",
        "lr_warmup_steps": warm,
        "lr_decay_steps": decay_steps,
        "lr_decay_style": style,
        "scheduler": "megatron.core.optimizer_param_scheduler.OptimizerParamScheduler",
    })
    out["scheduler_args"] = _scheduler_args(out)
    return out


def make_scheduler(optimizer, schedule_or_spec):
    """Build a fresh Megatron OptimizerParamScheduler driving ``optimizer``."""
    schedule = (schedule_or_spec if "lr_decay_style" in schedule_or_spec
                else normalize(schedule_or_spec))
    return _scheduler_class()(optimizer, **_scheduler_args(schedule))


def _scheduler(schedule):
    key = json.dumps(schedule, sort_keys=True, separators=(",", ":"))
    entry = _CACHE.get(key)
    if entry is None:
        optimizer = _ParamGroupOptimizer()
        entry = (optimizer, make_scheduler(optimizer, schedule))
        _CACHE[key] = entry
    return entry


def learning_rate(schedule, step):
    """Return the exact LR for absolute update ``step`` (1-indexed).

    Megatron's OptimizerParamScheduler computes the value and writes it into
    optimizer.param_groups; the thin alignment below only translates pkg0's
    update counter to the scheduler's num_steps clock.
    """
    if schedule is None:
        return None
    if not isinstance(step, int) or isinstance(step, bool) or step < 1:
        raise ValueError("step must be a positive integer")
    if "lr_decay_style" not in schedule:
        schedule = normalize(schedule)
    start, updates = schedule["start_step"], schedule["updates"]
    fresh = step - start + 1
    if fresh < 1:
        raise ValueError(f"schedule starts at step {start}, got {step}")
    if fresh > updates:
        return schedule.get("lr_final", schedule["lr"])
    kind = schedule["kind"]
    warm = schedule.get("warmup", 0)
    if kind == "cosine":
        # The first post-warmup update uses full lr; later updates follow the
        # pkg0 cosine grid ending exactly at lr_final on the last update.
        num_steps = fresh if fresh <= warm else fresh - 1
    else:
        num_steps = fresh
    optimizer, scheduler = _scheduler(schedule)
    scheduler.num_steps = int(num_steps)
    scheduler.step(0)
    return optimizer.param_groups[0]["lr"]
