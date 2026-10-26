"""Narrow, optional CPU-stage residual fit for the held-out X5 dense shape.

Targets are MEASURED-PHYS exclusive CPU work from strict raw traces minus
SIM-TICK exclusive stage work. They are not E2E wall-stage residuals and do
not add a cache-miss cost. The fit is scoped to g5l2, widths 960..1344 in
64-column increments, and the current p5_steady source path.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from statistics import mean

from .trace import TICKS_HZ

TRAIN_WIDTHS = (1344, 1024, 1088)
HOLDOUT_WIDTHS = (960, 1152)
SUPPORTED_WIDTHS = (960, 1024, 1088, 1152, 1216, 1280, 1344)
STEP_AT_WIDTH = 1024

# Residuals are ms/token, MEASURED-PHYS exclusive CPU stage work minus
# SIM-TICK exclusive CPU stage work. Raw strict traces are retained privately;
# the aggregate values and their provenance are reported in the companion note.
EXCLUSIVE_STAGE_RESIDUAL_MS = {
    "act": {960: -1.393298667, 1024: -2.051805333, 1088: -0.154096000, 1152: -1.201200000, 1344: -0.226810667},
    "afin": {960: 0.225224000, 1024: 0.201928000, 1088: 0.215965333, 1152: 0.232232000, 1344: 0.046066667},
    "akey": {960: 0.307421333, 1024: 0.218464000, 1088: 0.199629333, 1152: 0.014789333, 1344: -0.011205333},
    "aquant": {960: -0.249189333, 1024: -0.074901333, 1088: -0.219933333, 1152: -0.241701333, 1344: -0.045842667},
    "asoft": {960: 0.552544000, 1024: 0.013042667, 1088: 0.238690667, 1152: 0.453792000, 1344: 0.572864000},
    "aval": {960: 0.067000000, 1024: 0.088330667, 1088: 0.160162667, 1152: 0.218554667, 1344: 0.106005333},
    "embed": {960: 0.021085333, 1024: 0.266368000, 1088: 0.672445333, 1152: 0.487765333, 1344: 0.082989333},
    "epilogue": {960: -3.709242667, 1024: -2.787202667, 1088: -1.825136000, 1152: -0.209266667, 1344: -0.059770667},
    "gemv": {960: -4.545874667, 1024: -3.954440000, 1088: -3.205189333, 1152: -2.554098667, 1344: 0.043840000},
    "head": {960: 0.057480000, 1024: 0.029216000, 1088: 0.012581333, 1152: 0.058168000, 1344: 0.019314667},
    "kvstore": {960: -0.031349333, 1024: -0.045133333, 1088: 0.026608000, 1152: -0.050842667, 1344: -0.157400000},
    "norm": {960: -0.373128000, 1024: -0.254634667, 1088: 0.568994667, 1152: 0.769448000, 1344: 0.524042667},
    "quant": {960: 2.210776000, 1024: 1.533957333, 1088: 2.500114667, 1152: 2.087685333, 1344: -0.135234667},
    "rope": {960: -0.036754667, 1024: -0.062338667, 1088: -0.038706667, 1152: 0.247122667, 1344: 0.083330667},
}

CPU_BUSY_RESIDUAL_MS = {
    960: -7.816192,
    1024: -7.517661333,
    1088: -2.101346667,
    1152: -0.313072,
    1344: 0.584130667,
}

CACHE_CPU_RESIDUAL_MS = {
    960: -0.410431333,
    1024: -0.368962667,
    1088: -0.709437333,
    1152: -0.556976,
    1344: 0.008266667,
}

UNATTRIBUTED_CPU_RESIDUAL_MS = {
    960: 0.295693333,
    1024: 0.362746667,
    1088: 0.084744000,
    1152: 0.571517333,
    1344: 0.359648000,
}


def _check_width(width: int) -> None:
    if width not in SUPPORTED_WIDTHS:
        raise ValueError(
            "CPU-stage residual fit supports only g5l2 widths "
            "960..1344 in 64-column increments"
        )


def _sse(points, predict) -> float:
    return sum((predict(width) - value) ** 2 for width, value in points)


def fit_one_stage(stage: str) -> dict:
    """Select fixed, linear, or 4 KiB-step residual model on training widths."""
    values = EXCLUSIVE_STAGE_RESIDUAL_MS[stage]
    points = sorted((width, values[width]) for width in TRAIN_WIDTHS)

    fixed_value = mean(value for _, value in points)
    fixed = {
        "kind": "fixed",
        "value_ms": fixed_value,
        "sse_ms2": _sse(points, lambda _width: fixed_value),
    }

    center = mean(width for width, _ in points)
    centered_value = fixed_value
    slope = sum((width - center) * (value - centered_value)
                for width, value in points) / sum((width - center) ** 2
                                                  for width, _ in points)
    linear = {
        "kind": "linear",
        "center_width": center,
        "value_at_center_ms": centered_value,
        "slope_ms_per_column": slope,
        "sse_ms2": _sse(
            points,
            lambda width: centered_value + slope * (width - center),
        ),
    }

    low = mean(value for width, value in points if width <= STEP_AT_WIDTH)
    high = mean(value for width, value in points if width > STEP_AT_WIDTH)
    step = {
        "kind": "step_4k",
        "cutoff_width": STEP_AT_WIDTH,
        "low_ms": low,
        "high_ms": high,
        "sse_ms2": _sse(
            points, lambda width: low if width <= STEP_AT_WIDTH else high
        ),
    }

    candidates = (fixed, linear, step)
    priority = {"fixed": 0, "linear": 1, "step_4k": 2}
    chosen = min(candidates, key=lambda row: (row["sse_ms2"], priority[row["kind"]]))
    return {
        **chosen,
        "training_widths": TRAIN_WIDTHS,
        "candidate_sse_ms2": {candidate["kind"]: candidate["sse_ms2"]
                              for candidate in candidates},
    }


def predict_one(model: dict, width: int) -> float:
    kind = model["kind"]
    if kind == "fixed":
        return model["value_ms"]
    if kind == "linear":
        return (model["value_at_center_ms"]
                + model["slope_ms_per_column"] * (width - model["center_width"]))
    if kind == "step_4k":
        return model["low_ms"] if width <= model["cutoff_width"] else model["high_ms"]
    raise ValueError("unknown stage residual model: " + str(kind))


def predict_stage_residuals(width: int) -> dict[str, float]:
    _check_width(width)
    return {
        stage: predict_one(fit_one_stage(stage), width)
        for stage in sorted(EXCLUSIVE_STAGE_RESIDUAL_MS)
    }


def nonstage_cpu_busy_residual_ms(width: int) -> float:
    """Fit's separately retained CPU-busy remainder, never assigned to cache."""
    if width not in TRAIN_WIDTHS + HOLDOUT_WIDTHS:
        raise ValueError("busy residual available only at five measured widths")
    all_stage = sum(EXCLUSIVE_STAGE_RESIDUAL_MS[stage][width]
                    for stage in EXCLUSIVE_STAGE_RESIDUAL_MS)
    return CPU_BUSY_RESIDUAL_MS[width] - all_stage


def training_nonstage_mean_ms() -> float:
    return mean(nonstage_cpu_busy_residual_ms(width) for width in TRAIN_WIDTHS)


def fit_report() -> dict:
    """Return reproducible per-stage fit and true held-out score tables."""
    models = {stage: fit_one_stage(stage)
              for stage in sorted(EXCLUSIVE_STAGE_RESIDUAL_MS)}
    rows = []
    for stage, model in models.items():
        row = {
            "stage": stage,
            "train_residual_ms": {width: EXCLUSIVE_STAGE_RESIDUAL_MS[stage][width]
                                  for width in TRAIN_WIDTHS},
            "model": model,
        }
        for width in HOLDOUT_WIDTHS:
            predicted = predict_one(model, width)
            actual = EXCLUSIVE_STAGE_RESIDUAL_MS[stage][width]
            row[f"pred_{width}_ms"] = predicted
            row[f"actual_{width}_ms"] = actual
            row[f"error_{width}_ms"] = predicted - actual
        rows.append(row)

    validation = {}
    for width in HOLDOUT_WIDTHS:
        predicted_stage_sum = sum(predict_one(model, width)
                                  for model in models.values())
        actual_stage_sum = sum(EXCLUSIVE_STAGE_RESIDUAL_MS[stage][width]
                               for stage in EXCLUSIVE_STAGE_RESIDUAL_MS)
        predicted_busy_residual = predicted_stage_sum + training_nonstage_mean_ms()
        actual_busy_residual = CPU_BUSY_RESIDUAL_MS[width]
        validation[width] = {
            "predicted_stage_sum_ms": predicted_stage_sum,
            "actual_stage_sum_ms": actual_stage_sum,
            "stage_sum_error_ms": predicted_stage_sum - actual_stage_sum,
            "stage_mae_ms": mean(abs(row[f"error_{width}_ms"]) for row in rows),
            "stage_max_abs_error_ms": max(abs(row[f"error_{width}_ms"]) for row in rows),
            "predicted_cpu_busy_residual_ms": predicted_busy_residual,
            "actual_cpu_busy_residual_ms": actual_busy_residual,
            "cpu_busy_error_ms": predicted_busy_residual - actual_busy_residual,
        }

    return {
        "shape_scope": "p5_steady, g5l2, current dense X5 source path",
        "training_widths": TRAIN_WIDTHS,
        "holdout_widths": HOLDOUT_WIDTHS,
        "fit_candidates": ("fixed", "linear", "step_4k"),
        "step_cutoff_width": STEP_AT_WIDTH,
        "tie_order": ("fixed", "linear", "step_4k"),
        "nonstage_cpu_busy_residual_train_ms": {
            width: nonstage_cpu_busy_residual_ms(width) for width in TRAIN_WIDTHS
        },
        "nonstage_cpu_busy_residual_train_mean_ms": training_nonstage_mean_ms(),
        "stage_rows": rows,
        "validation": validation,
    }


def _allocate_ticks(target_ticks: int, indexes: list[int], program: list) -> dict[int, int]:
    if not target_ticks:
        return {}
    weights = [max(0, program[index].delay) for index in indexes]
    total_weight = sum(weights)
    if not total_weight:
        raise ValueError("cannot allocate stage correction across zero-work instructions")
    magnitude = abs(target_ticks)
    exact = [magnitude * weight / total_weight for weight in weights]
    allocations = [int(value) for value in exact]
    remainder = magnitude - sum(allocations)
    order = sorted(range(len(indexes)), key=lambda i: (-(exact[i] - allocations[i]), indexes[i]))
    for i in order[:remainder]:
        allocations[i] += 1
    sign = 1 if target_ticks > 0 else -1
    result = {index: sign * amount for index, amount in zip(indexes, allocations) if amount}
    if sign < 0 and any(program[index].delay + delta < 0 for index, delta in result.items()):
        raise ValueError("stage residual would make a CPU instruction negative")
    return result


def apply_stage_residual_fit(program: list, width: int) -> tuple[list, dict]:
    """Adjust each token's stage_cpu instructions by the fitted residual.

    Deltas are distributed proportionally over existing exclusive CPU-work
    instructions inside each stage, preserving their within-stage shape. The
    routine leaves cache and unattributed instructions unchanged.
    """
    residuals = predict_stage_residuals(width)
    by_token_stage: dict[tuple[int, str], list[int]] = defaultdict(list)
    token = None
    active_stage = None
    for index, ins in enumerate(program):
        if ins.kind == "TOKEN_BEG":
            token = ins.arg
        if ins.kind == "STAGE_BEG":
            active_stage = ins.detail
        if active_stage is not None and ins.category == "stage_cpu":
            by_token_stage[(token, active_stage)].append(index)
        if ins.kind == "STAGE_END":
            active_stage = None

    tokens = sorted({token_id for token_id, _stage in by_token_stage})
    if not tokens:
        raise ValueError("calibration has no exclusive stage CPU instructions")
    changes: dict[int, int] = {}
    applied_ticks = {}
    for token_id in tokens:
        for stage, residual_ms in residuals.items():
            indexes = by_token_stage.get((token_id, stage), [])
            if not indexes:
                raise ValueError(f"calibration token {token_id} lacks stage {stage}")
            target = round(residual_ms * TICKS_HZ / 1000.0)
            allocation = _allocate_ticks(target, indexes, program)
            changes.update(allocation)
            applied_ticks[(token_id, stage)] = target

    adjusted = [replace(ins, delay=ins.delay + changes.get(index, 0))
                for index, ins in enumerate(program)]
    per_stage_ticks = {
        stage: round(residual_ms * TICKS_HZ / 1000.0)
        for stage, residual_ms in residuals.items()
    }
    return adjusted, {
        "width": width,
        "stage_residual_ms_by_stage": residuals,
        "stage_adjustment_ticks_per_token": per_stage_ticks,
        "tokens_adjusted": tokens,
        "fitted_stage_sum_ms": sum(residuals.values()),
    }
