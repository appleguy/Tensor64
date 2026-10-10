"""Fit provenance-bound N64 cost models from direct physical primitives.

Composed layer records are useful validation evidence, but they are not used as
primitive fit samples. A calibrated profile must be bound to a runtime capture
and every fit sample must be a complete physical-console observation.
"""

from __future__ import annotations

import argparse
import json
from fractions import Fraction
from math import ceil
from statistics import median
from pathlib import Path
from typing import Any

from .ids import stable_id
from .manifests import load_json


CALIBRATION_SCHEMA_VERSION = 1
CALIBRATION_KIND = "tensor64_physical_cost_calibration"
PHYSICAL_CLOCK_DOMAIN = "physical_console_cp0_count"
RUNTIME_PROFILE_BINDING = "runtime_captured"
COST_PRIMITIVE_TAG = "T64BENCH/COST_PRIMITIVE"

OPTIONAL_LINEAGE_PREFIXES = {
    "model_revision_id": "t64:model_revision:v1:",
    "layout_id": "t64:layout:v1:",
    "candidate_id": "t64:candidate:v1:",
    "mapping_id": "t64:mapping:v1:",
    "plan_node_id": "t64:plan_node:v1:",
}

EVENT_FEATURES = {
    "PI_SLAB_FETCH": ("bytes", "pi_issue_to_observed_completion"),
    "CPU_ACTIVATION_QUANTIZATION": ("bytes_rw", "cpu_elapsed"),
    "SP_DMA_ACTIVATION_TO_DMEM": ("bytes", "sp_dma_issue_to_completion"),
    "SP_DMA_WEIGHT_TO_DMEM": ("bytes", "sp_dma_issue_to_completion"),
    "RSP_GEMV_CHUNK": ("macs", "rsp_submit_to_observed_drain"),
    "SP_DMA_GROUP_DOT_TO_RDRAM": ("bytes", "sp_dma_issue_to_completion"),
    "CPU_RSP_WAIT_AND_INVALIDATE": ("bytes", "cpu_elapsed"),
    "CPU_AFFINE_EPILOGUE": ("bytes_rw", "cpu_elapsed"),
}
TRANSFER_SURFACE_EVENTS = {
    "PI_SLAB_FETCH",
    "SP_DMA_ACTIVATION_TO_DMEM",
    "SP_DMA_WEIGHT_TO_DMEM",
    "SP_DMA_GROUP_DOT_TO_RDRAM",
}
TRANSFER_DIMENSION_KEYS = {
    "PI_SLAB_FETCH": ("rdram_mod_16",),
    "SP_DMA_ACTIVATION_TO_DMEM": ("rdram_mod_16", "rsp_dmem_mod_16"),
    "SP_DMA_WEIGHT_TO_DMEM": ("rdram_mod_16", "rsp_dmem_mod_16"),
    "SP_DMA_GROUP_DOT_TO_RDRAM": ("rdram_mod_16", "rsp_dmem_mod_16"),
}
CHUNKED_PI_DURATION_SEMANTICS = (
    "pi_chunk_sequence_issue_to_observed_completion"
)
EVENT_WORK_BOUNDARIES = {
    "PI_SLAB_FETCH": {"pi_dma_to_rdram"},
    "CPU_ACTIVATION_QUANTIZATION": {"cpu_quantize_and_group_sum"},
    "SP_DMA_ACTIVATION_TO_DMEM": {"sp_dma_transfer"},
    "SP_DMA_WEIGHT_TO_DMEM": {"sp_dma_transfer"},
    "RSP_GEMV_CHUNK": {
        "gemv_command_including_internal_sp_dma",
        "rsp_vector_dot_compute_only",
    },
    "SP_DMA_GROUP_DOT_TO_RDRAM": {"sp_dma_transfer"},
    "CPU_RSP_WAIT_AND_INVALIDATE": {"drained_rsp_wait_plus_invalidate"},
    "CPU_AFFINE_EPILOGUE": {"cpu_affine_epilogue"},
}


class CalibrationError(ValueError):
    """Raised when physical evidence cannot support a cost calibration."""


def _fraction(value: Any, field: str) -> Fraction:
    if not isinstance(value, dict):
        raise CalibrationError(f"{field} must be a numerator/denominator pair")
    numerator = value.get("numerator")
    denominator = value.get("denominator")
    if (
        not isinstance(numerator, int)
        or isinstance(numerator, bool)
        or not isinstance(denominator, int)
        or isinstance(denominator, bool)
        or denominator <= 0
    ):
        raise CalibrationError(f"{field} has an invalid rational value")
    return Fraction(numerator, denominator)


def _positive_int(value: Any, field: str, *, allow_zero: bool = False) -> int:
    minimum = 0 if allow_zero else 1
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise CalibrationError(f"{field} must be an integer >= {minimum}")
    return value


def observation_from_measurement(record: dict[str, Any]) -> dict[str, Any]:
    """Convert one normalized direct primitive record to a fit observation.

    The target telemetry row is `T64BENCH,COST_PRIMITIVE`. Aggregate
    `LAYER_ARCHETYPE`, `PI_SP_CONTENTION`, and RSP commands measured under a
    different kernel are intentionally not accepted by this adapter.
    """
    if record.get("tag") != COST_PRIMITIVE_TAG:
        raise CalibrationError("only direct COST_PRIMITIVE records can fit node costs")
    if record.get("source_kind") != "physical":
        raise CalibrationError("Ares observations cannot fit physical cost models")
    if record.get("clock_domain") != PHYSICAL_CLOCK_DOMAIN:
        raise CalibrationError("cost observation is not in the physical CP0 clock domain")

    provenance = record.get("capture_provenance", {})
    if provenance.get("capture_state") != "complete":
        raise CalibrationError("partial or unvalidated captures cannot fit cost models")
    dimensions = record.get("hardware_profile_dimensions", {})
    if dimensions.get("profile_binding_status") != RUNTIME_PROFILE_BINDING:
        raise CalibrationError("hardware profile is not bound to a runtime capture")

    raw = record.get("raw_fields", {})
    measurements = record.get("measurements", {})
    event_kind = raw.get("event_kind")
    if event_kind not in EVENT_FEATURES:
        raise CalibrationError(f"unsupported primitive event kind {event_kind!r}")
    feature_kind, expected_semantics = EVENT_FEATURES[event_kind]
    if raw.get("feature_kind") != feature_kind:
        raise CalibrationError(f"{event_kind} requires feature kind {feature_kind}")
    duration_semantics = raw.get("duration_semantics")
    allowed_semantics = {expected_semantics}
    if event_kind == "PI_SLAB_FETCH":
        allowed_semantics.add(CHUNKED_PI_DURATION_SEMANTICS)
    if duration_semantics not in allowed_semantics:
        raise CalibrationError(f"{event_kind} requires duration semantics {expected_semantics}")

    feature_value = _positive_int(measurements.get("cost_feature_value"), "feature value")
    lower_ticks = _positive_int(
        measurements.get("cost_duration_lower_ticks"), "duration lower bound"
    )
    upper_ticks = _positive_int(
        measurements.get("cost_duration_upper_ticks"), "duration upper bound"
    )
    if upper_ticks < lower_ticks:
        raise CalibrationError("duration interval upper bound precedes its lower bound")

    run_id = record.get("run_id")
    event_index = record.get("event_index")
    hardware_profile_id = record.get("hardware_profile_id")
    calibration_revision = record.get("calibration_revision")
    if not isinstance(run_id, str) or not run_id.startswith("t64:run:v1:"):
        raise CalibrationError("cost sample is missing a stable run_id")
    if not isinstance(event_index, int) or isinstance(event_index, bool) or event_index < 0:
        raise CalibrationError("cost sample has an invalid event_index")
    if not isinstance(hardware_profile_id, str) or not hardware_profile_id.startswith(
        "t64:hardware_profile:v1:"
    ):
        raise CalibrationError("cost sample is missing a stable hardware_profile_id")
    if not isinstance(calibration_revision, str) or not calibration_revision.startswith(
        "t64:calibration_revision:v1:"
    ):
        raise CalibrationError("cost sample is missing a stable calibration_revision")

    observation = {
        "sample_id": stable_id("run", "cost_primitive", run_id, event_index, event_kind),
        "run_id": run_id,
        "event_index": event_index,
        "event_kind": event_kind,
        "feature_kind": feature_kind,
        "feature_value": feature_value,
        "duration_lower_ticks": lower_ticks,
        "duration_upper_ticks": upper_ticks,
        "source_tag": record["tag"],
        "source_kind": record["source_kind"],
        "capture_state": provenance["capture_state"],
        "clock_domain": record["clock_domain"],
        "hardware_profile_id": hardware_profile_id,
        "calibration_revision": calibration_revision,
        "profile_binding_status": dimensions["profile_binding_status"],
    }
    if duration_semantics != expected_semantics:
        observation["duration_semantics"] = duration_semantics
    work_boundary = raw.get("work_boundary")
    if work_boundary is not None:
        if work_boundary not in EVENT_WORK_BOUNDARIES[event_kind]:
            raise CalibrationError(f"{event_kind} has an unsupported work boundary")
        observation["work_boundary"] = work_boundary
    for field, prefix in OPTIONAL_LINEAGE_PREFIXES.items():
        value = record.get(field)
        if value is not None:
            if not isinstance(value, str) or not value.startswith(prefix):
                raise CalibrationError(f"cost sample has an invalid {field}")
            observation[field] = value
    dimension_keys = TRANSFER_DIMENSION_KEYS.get(event_kind, ())
    if dimension_keys and any(key in raw for key in dimension_keys):
        try:
            transfer_dimensions = {key: int(raw[key], 0) for key in dimension_keys}
        except (KeyError, ValueError) as exc:
            raise CalibrationError(
                f"{event_kind} has invalid transfer alignment dimensions"
            ) from exc
        rdram_mod16 = transfer_dimensions.get("rdram_mod_16")
        rsp_dmem_mod16 = transfer_dimensions.get("rsp_dmem_mod_16")
        if rdram_mod16 not in {0, 8} or (
            rsp_dmem_mod16 is not None and rsp_dmem_mod16 != 0
        ):
            raise CalibrationError(
                f"{event_kind} has unsupported transfer alignment dimensions"
            )
        observation["transfer_dimensions"] = transfer_dimensions
    if event_kind == "RSP_GEMV_CHUNK":
        kernel_id = raw.get("kernel_id")
        if not isinstance(kernel_id, str) or not kernel_id.startswith("t64:kernel:v1:"):
            raise CalibrationError("RSP primitive must carry the exact stable kernel_id")
        observation["kernel_id"] = kernel_id
    return observation


def _fit_affine_model(event_kind: str, observations: list[dict[str, Any]]) -> dict[str, Any]:
    feature_kind, _ = EVENT_FEATURES[event_kind]
    if len(observations) < 3:
        raise CalibrationError(f"{event_kind} needs at least three physical samples")
    feature_values = {item["feature_value"] for item in observations}
    if len(feature_values) < 2:
        raise CalibrationError(f"{event_kind} needs at least two measured feature sizes")
    default_semantics = EVENT_FEATURES[event_kind][1]
    duration_semantics = {
        item.get("duration_semantics", default_semantics) for item in observations
    }
    if len(duration_semantics) != 1:
        raise CalibrationError(
            f"{event_kind} combines incompatible duration semantics"
        )
    fitted_semantics = next(iter(duration_semantics))
    work_boundaries = {item.get("work_boundary") for item in observations}
    if len(work_boundaries) != 1:
        raise CalibrationError(
            f"{event_kind} combines incompatible work boundaries"
        )
    fitted_work_boundary = next(iter(work_boundaries))

    xs = [Fraction(item["feature_value"]) for item in observations]
    ys = [
        Fraction(item["duration_lower_ticks"] + item["duration_upper_ticks"], 2)
        for item in observations
    ]
    x_mean = sum(xs, Fraction()) / len(xs)
    y_mean = sum(ys, Fraction()) / len(ys)
    denominator = sum(((x - x_mean) ** 2 for x in xs), Fraction())
    if denominator == 0:
        raise CalibrationError(f"{event_kind} has no feature variation")
    unconstrained_slope = sum(
        ((x - x_mean) * (y - y_mean) for x, y in zip(xs, ys, strict=True)),
        Fraction(),
    ) / denominator

    # Durations cannot become cheaper solely because a transfer/work feature grows.
    # The least-squares solution under the physical slope >= 0 constraint is the
    # ordinary fit when its slope is positive, otherwise the constant y-mean fit.
    # A negative zero-feature intercept is allowed because predictions are strictly
    # bounded to the measured feature interval; require the fitted duration itself
    # to remain positive throughout that interval instead of extrapolating to x=0.
    if unconstrained_slope < 0:
        slope = Fraction()
        intercept = y_mean
        fit_method = "nonnegative_least_squares_constant_with_max_interval_residual"
    else:
        slope = unconstrained_slope
        intercept = y_mean - slope * x_mean
        fit_method = "nonnegative_least_squares_affine_with_max_interval_residual"

    minimum_feature = min(feature_values)
    maximum_feature = max(feature_values)
    if min(intercept + slope * minimum_feature, intercept + slope * maximum_feature) <= 0:
        raise CalibrationError(
            f"{event_kind} fit is nonphysical within its measured feature range"
        )

    worst_error = Fraction()
    for observation, x, y in zip(observations, xs, ys, strict=True):
        residual = abs(intercept + slope * x - y)
        half_interval = Fraction(
            observation["duration_upper_ticks"] - observation["duration_lower_ticks"], 2
        )
        worst_error = max(worst_error, residual + half_interval)
    uncertainty_ticks = max(1, ceil(worst_error))

    model: dict[str, Any] = {
        "feature_kind": feature_kind,
        "fit_method": fit_method,
        "intercept_ticks": {
            "numerator": intercept.numerator,
            "denominator": intercept.denominator,
        },
        "slope_ticks_per_unit": {
            "numerator": slope.numerator,
            "denominator": slope.denominator,
        },
        "uncertainty_ticks": uncertainty_ticks,
        "validated_feature_range": {
            "minimum": min(feature_values),
            "maximum": max(feature_values),
        },
        "sample_ids": sorted(item["sample_id"] for item in observations),
        "sample_count": len(observations),
    }
    if fitted_work_boundary is not None:
        model["work_boundary"] = fitted_work_boundary
    if event_kind == "RSP_GEMV_CHUNK":
        kernel_ids = {item.get("kernel_id") for item in observations}
        if len(kernel_ids) != 1:
            raise CalibrationError("RSP fit combines different kernel identities")
        model["kernel_id"] = next(iter(kernel_ids))
    if event_kind == "PI_SLAB_FETCH" and fitted_semantics != default_semantics:
        model["duration_semantics"] = fitted_semantics
    return model


def _fit_transfer_points(
    event_kind: str, observations: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    feature_values = sorted({item["feature_value"] for item in observations})
    if len(observations) < 3:
        raise CalibrationError(f"{event_kind} needs at least three physical samples")
    if len(feature_values) < 2:
        raise CalibrationError(f"{event_kind} needs at least two measured feature sizes")
    points: list[dict[str, Any]] = []
    running_lower = 1
    running_estimate = Fraction(1, 1)
    running_upper = 1
    for feature in feature_values:
        rows = [item for item in observations if item["feature_value"] == feature]
        midpoints = sorted(
            Fraction(item["duration_lower_ticks"] + item["duration_upper_ticks"], 2)
            for item in rows
        )
        count = len(midpoints)
        if count % 2:
            estimate = midpoints[count // 2]
        else:
            estimate = (midpoints[count // 2 - 1] + midpoints[count // 2]) / 2
        lower = min(item["duration_lower_ticks"] for item in rows)
        upper = max(item["duration_upper_ticks"] for item in rows)

        # More transferred bytes cannot physically require less service. Preserve
        # noisy measurements as raw bounds while projecting the pricing surface
        # onto a monotone envelope rather than fitting a misleading negative slope.
        running_lower = max(running_lower, lower)
        running_estimate = max(running_estimate, estimate, Fraction(running_lower))
        running_upper = max(running_upper, upper, ceil(running_estimate))
        points.append({
            "feature_value": feature,
            "lower_ticks": running_lower,
            "estimate_ticks": {
                "numerator": running_estimate.numerator,
                "denominator": running_estimate.denominator,
            },
            "upper_ticks": running_upper,
            "raw_lower_ticks": lower,
            "raw_estimate_ticks": {
                "numerator": estimate.numerator,
                "denominator": estimate.denominator,
            },
            "raw_upper_ticks": upper,
            "sample_count": len(rows),
        })
    return points, {"minimum": feature_values[0], "maximum": feature_values[-1]}


def _fit_transfer_surface(
    event_kind: str, observations: list[dict[str, Any]]
) -> dict[str, Any]:
    if event_kind not in TRANSFER_SURFACE_EVENTS:
        raise CalibrationError(f"{event_kind} is not a transfer-surface event")
    if len(observations) < 3:
        raise CalibrationError(f"{event_kind} needs at least three physical samples")
    default_semantics = EVENT_FEATURES[event_kind][1]
    semantics = {
        item.get("duration_semantics", default_semantics) for item in observations
    }
    if len(semantics) != 1:
        raise CalibrationError(f"{event_kind} combines incompatible duration semantics")
    fitted_semantics = next(iter(semantics))
    work_boundaries = {item.get("work_boundary") for item in observations}
    if len(work_boundaries) != 1:
        raise CalibrationError(f"{event_kind} combines incompatible work boundaries")
    fitted_work_boundary = next(iter(work_boundaries))

    dimension_rows = [item.get("transfer_dimensions") for item in observations]
    has_dimensions = [item is not None for item in dimension_rows]
    if any(has_dimensions) and not all(has_dimensions):
        raise CalibrationError(
            f"{event_kind} mixes dimensioned and dimensionless transfer evidence"
        )

    model: dict[str, Any] = {
        "model_kind": "piecewise_monotone_transfer_surface_v1",
        "feature_kind": EVENT_FEATURES[event_kind][0],
        "fit_method": (
            "empirical_per_size_median_monotone_envelope_piecewise_linear_interpolation"
        ),
        "interpolation": "linear_between_adjacent_measured_feature_sizes",
        "extrapolation": "forbidden",
        "sample_ids": sorted(item["sample_id"] for item in observations),
        "sample_count": len(observations),
    }
    if all(has_dimensions):
        dimension_keys = list(TRANSFER_DIMENSION_KEYS[event_kind])
        grouped: dict[tuple[int, ...], list[dict[str, Any]]] = {}
        for item in observations:
            dims = item["transfer_dimensions"]
            if set(dims) != set(dimension_keys):
                raise CalibrationError(
                    f"{event_kind} transfer dimensions do not match its calibration schema"
                )
            key = tuple(dims[name] for name in dimension_keys)
            grouped.setdefault(key, []).append(item)
        surfaces = []
        ranges = set()
        for key, rows in sorted(grouped.items()):
            points, feature_range = _fit_transfer_points(event_kind, rows)
            ranges.add((feature_range["minimum"], feature_range["maximum"]))
            surfaces.append({
                "dimensions": dict(zip(dimension_keys, key, strict=True)),
                "points": points,
                "validated_feature_range": feature_range,
                "sample_count": len(rows),
            })
        if len(ranges) != 1:
            raise CalibrationError(
                f"{event_kind} alignment surfaces do not share measured size support"
            )
        minimum, maximum = next(iter(ranges))
        model["dimension_keys"] = dimension_keys
        model["surfaces"] = surfaces
        model["validated_feature_range"] = {
            "minimum": minimum, "maximum": maximum
        }
    else:
        points, feature_range = _fit_transfer_points(event_kind, observations)
        model["points"] = points
        model["validated_feature_range"] = feature_range

    if fitted_work_boundary is not None:
        model["work_boundary"] = fitted_work_boundary
    if event_kind == "PI_SLAB_FETCH" and fitted_semantics != default_semantics:
        model["duration_semantics"] = fitted_semantics
    return model

def _fit_cost_model(event_kind: str, observations: list[dict[str, Any]]) -> dict[str, Any]:
    if event_kind in TRANSFER_SURFACE_EVENTS:
        return _fit_transfer_surface(event_kind, observations)
    return _fit_affine_model(event_kind, observations)


def _ratio_pair(numerator: int, denominator: int) -> dict[str, int]:
    fraction = Fraction(numerator, denominator)
    return {"numerator": fraction.numerator, "denominator": fraction.denominator}


def _overlap_fraction_of_shorter(
    first_isolated: int, second_isolated: int, mixed_wall: int
) -> dict[str, int]:
    shorter = min(first_isolated, second_isolated)
    overlap_credit = max(0, min(shorter, first_isolated + second_isolated - mixed_wall))
    return _ratio_pair(overlap_credit, shorter)


def _ratio_fraction(value: dict[str, int]) -> Fraction:
    return Fraction(value["numerator"], value["denominator"])


def _pairwise_contention_models(
    rdram_levels: list[dict[str, Any]],
    pi_sp_levels: list[dict[str, Any]],
    cpu_pi_levels: list[dict[str, Any]],
) -> dict[str, Any]:
    models: dict[str, Any] = {}

    cpu_sp_overlap = [
        _overlap_fraction_of_shorter(
            row["cpu_isolated_ticks_median"],
            row["sp_isolated_ticks_median"],
            row["mixed_wall_ticks_median"],
        )
        for row in rdram_levels
    ]
    if cpu_sp_overlap:
        max_overlap = max(map(_ratio_fraction, cpu_sp_overlap))
        policy = (
            "physical_serialize"
            if max_overlap <= Fraction(1, 20)
            else "conservative_serialize_partial_overlap_unmodeled"
        )
        models["cpu|sp_dma"] = {
            "resources": ["cpu", "sp_dma"],
            "evidence_status": "physical_measured",
            "policy": policy,
            "level_count": len(rdram_levels),
            "overlap_fraction_of_shorter_by_level": cpu_sp_overlap,
            "max_overlap_fraction_of_shorter": _ratio_pair(
                max_overlap.numerator, max_overlap.denominator
            ),
        }
    else:
        models["cpu|sp_dma"] = {
            "resources": ["cpu", "sp_dma"],
            "evidence_status": "unmeasured",
            "policy": "conservative_serialize_unmeasured",
        }

    pi_sp_overlap = [
        _overlap_fraction_of_shorter(
            row["pi_isolated_ticks_median"],
            row["sp_isolated_ticks_median"],
            row["mixed_wall_ticks_median"],
        )
        for row in pi_sp_levels
    ]
    if pi_sp_overlap:
        min_overlap = min(map(_ratio_fraction, pi_sp_overlap))
        if min_overlap >= Fraction(4, 5):
            pi_slowdowns = [
                Fraction(
                    max(row["mixed_wall_ticks_median"], row["pi_isolated_ticks_median"]),
                    row["pi_isolated_ticks_median"],
                )
                for row in pi_sp_levels
            ]
            sp_slowdowns = [
                Fraction(
                    max(row["mixed_sp_drain_ticks_median"], row["sp_isolated_ticks_median"]),
                    row["sp_isolated_ticks_median"],
                )
                for row in pi_sp_levels
            ]
            pi_slowdown_estimate = median(pi_slowdowns)
            sp_slowdown_estimate = median(sp_slowdowns)
            pi_slowdown = max(pi_slowdowns)
            sp_slowdown = max(sp_slowdowns)
            models["pi_dma|sp_dma"] = {
                "resources": ["pi_dma", "sp_dma"],
                "evidence_status": "physical_measured",
                "policy": "physical_concurrent_slowdown",
                "level_count": len(pi_sp_levels),
                "overlap_fraction_of_shorter_by_level": pi_sp_overlap,
                "min_overlap_fraction_of_shorter": _ratio_pair(
                    min_overlap.numerator, min_overlap.denominator
                ),
                "duration_multiplier_estimate": {
                    "pi_dma": _ratio_pair(
                        pi_slowdown_estimate.numerator, pi_slowdown_estimate.denominator
                    ),
                    "sp_dma": _ratio_pair(
                        sp_slowdown_estimate.numerator, sp_slowdown_estimate.denominator
                    ),
                },
                "duration_multiplier_upper": {
                    "pi_dma": _ratio_pair(pi_slowdown.numerator, pi_slowdown.denominator),
                    "sp_dma": _ratio_pair(sp_slowdown.numerator, sp_slowdown.denominator),
                },
            }
        else:
            models["pi_dma|sp_dma"] = {
                "resources": ["pi_dma", "sp_dma"],
                "evidence_status": "physical_measured",
                "policy": "conservative_serialize_partial_overlap_unmodeled",
                "level_count": len(pi_sp_levels),
                "overlap_fraction_of_shorter_by_level": pi_sp_overlap,
            }
    else:
        models["pi_dma|sp_dma"] = {
            "resources": ["pi_dma", "sp_dma"],
            "evidence_status": "unmeasured",
            "policy": "conservative_serialize_unmeasured",
        }

    cpu_pi_overlap = [
        _overlap_fraction_of_shorter(
            row["cpu_isolated_ticks_median"],
            row["pi_isolated_ticks_median"],
            row["mixed_wall_ticks_median"],
        )
        for row in cpu_pi_levels
    ]
    if cpu_pi_overlap:
        min_overlap = min(map(_ratio_fraction, cpu_pi_overlap))
        if min_overlap >= Fraction(4, 5):
            cpu_slowdowns = [
                Fraction(
                    max(row["cpu_mixed_ticks_median"], row["cpu_isolated_ticks_median"]),
                    row["cpu_isolated_ticks_median"],
                )
                for row in cpu_pi_levels
            ]
            pi_slowdowns = [
                Fraction(
                    max(row["pi_mixed_ticks_median"], row["pi_isolated_ticks_median"]),
                    row["pi_isolated_ticks_median"],
                )
                for row in cpu_pi_levels
            ]
            cpu_estimate = median(cpu_slowdowns)
            pi_estimate = median(pi_slowdowns)
            cpu_upper = max(cpu_slowdowns)
            pi_upper = max(pi_slowdowns)
            models["cpu|pi_dma"] = {
                "resources": ["cpu", "pi_dma"],
                "evidence_status": "physical_measured",
                "policy": "physical_concurrent_slowdown",
                "level_count": len(cpu_pi_levels),
                "overlap_fraction_of_shorter_by_level": cpu_pi_overlap,
                "min_overlap_fraction_of_shorter": _ratio_pair(
                    min_overlap.numerator, min_overlap.denominator
                ),
                "duration_multiplier_estimate": {
                    "cpu": _ratio_pair(cpu_estimate.numerator, cpu_estimate.denominator),
                    "pi_dma": _ratio_pair(pi_estimate.numerator, pi_estimate.denominator),
                },
                "duration_multiplier_upper": {
                    "cpu": _ratio_pair(cpu_upper.numerator, cpu_upper.denominator),
                    "pi_dma": _ratio_pair(pi_upper.numerator, pi_upper.denominator),
                },
            }
        elif max(map(_ratio_fraction, cpu_pi_overlap)) <= Fraction(1, 20):
            max_overlap = max(map(_ratio_fraction, cpu_pi_overlap))
            models["cpu|pi_dma"] = {
                "resources": ["cpu", "pi_dma"],
                "evidence_status": "physical_measured",
                "policy": "physical_serialize",
                "level_count": len(cpu_pi_levels),
                "overlap_fraction_of_shorter_by_level": cpu_pi_overlap,
                "max_overlap_fraction_of_shorter": _ratio_pair(
                    max_overlap.numerator, max_overlap.denominator
                ),
            }
        else:
            models["cpu|pi_dma"] = {
                "resources": ["cpu", "pi_dma"],
                "evidence_status": "physical_measured",
                "policy": "conservative_serialize_partial_overlap_unmodeled",
                "level_count": len(cpu_pi_levels),
                "overlap_fraction_of_shorter_by_level": cpu_pi_overlap,
            }
    else:
        models["cpu|pi_dma"] = {
            "resources": ["cpu", "pi_dma"],
            "evidence_status": "unmeasured",
            "policy": "conservative_serialize_unmeasured",
        }
    measured = sum(
        model["evidence_status"] == "physical_measured"
        for model in models.values()
    )
    return {
        "status": (
            "physical_pairwise_complete"
            if measured == len(models)
            else "partial_physical_pairwise"
            if measured
            else "no_physical_pairwise_evidence"
        ),
        "fallback_policy": "serialize_unmeasured_or_partially_modeled_pairs",
        "pairs": models,
    }


def summarize_contention_evidence(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize complete physical contention evidence without fitting node costs."""
    usable = [
        record for record in records
        if record.get("source_kind") == "physical"
        and record.get("capture_provenance", {}).get("capture_state") == "complete"
    ]

    def grouped(tag: str) -> dict[str, dict[str, list[dict[str, Any]]]]:
        out: dict[str, dict[str, list[dict[str, Any]]]] = {}
        for record in usable:
            if record.get("tag") != tag:
                continue
            raw = record.get("raw_fields", {})
            level = str(raw.get("level", "0"))
            mode = str(raw.get("mode", ""))
            out.setdefault(level, {}).setdefault(mode, []).append(record)
        return out

    rdram_levels = []
    for level, modes in sorted(grouped("RDRAM_CONTENTION").items(), key=lambda item: int(item[0], 0)):
        if not all(name in modes for name in ("cpu_only", "sp_dma_only", "cpu_plus_sp_dma")):
            continue
        cpu_iso = int(median(
            r["measurements"]["cpu_rdram_observed_ticks"] for r in modes["cpu_only"]
        ))
        sp_iso = int(median(
            r["measurements"]["sp_observed_ticks"] for r in modes["sp_dma_only"]
        ))
        cpu_mix = int(median(
            r["measurements"]["cpu_rdram_observed_ticks"] for r in modes["cpu_plus_sp_dma"]
        ))
        wall_mix = int(median(
            r["measurements"]["wall_ticks"] for r in modes["cpu_plus_sp_dma"]
        ))
        rdram_levels.append({
            "level": int(level, 0),
            "sample_counts": {name: len(rows) for name, rows in sorted(modes.items())},
            "cpu_isolated_ticks_median": cpu_iso,
            "sp_isolated_ticks_median": sp_iso,
            "cpu_mixed_ticks_median": cpu_mix,
            "mixed_wall_ticks_median": wall_mix,
            "cpu_slowdown_ratio": _ratio_pair(cpu_mix, cpu_iso),
            "combined_isolated_work_over_mixed_wall_ratio": _ratio_pair(
                cpu_iso + sp_iso, wall_mix
            ),
        })

    pi_sp_levels = []
    for level, modes in sorted(grouped("PI_SP_CONTENTION").items(), key=lambda item: int(item[0], 0)):
        if not all(name in modes for name in ("pi_only", "sp_dma_only", "pi_plus_sp_dma")):
            continue
        pi_iso = int(median(
            r["measurements"]["pi_issue_to_observed_completion_ticks"] for r in modes["pi_only"]
        ))
        sp_iso = int(median(
            r["measurements"]["sp_observed_ticks"] for r in modes["sp_dma_only"]
        ))
        wall_mix = int(median(
            r["measurements"]["wall_ticks"] for r in modes["pi_plus_sp_dma"]
        ))
        sp_drain = int(median(
            r["measurements"]["overlap_start_to_sp_drain_ticks"] for r in modes["pi_plus_sp_dma"]
        ))
        pi_tail = int(median(
            r["measurements"]["pi_exposed_wait_after_sp_drain_ticks"] for r in modes["pi_plus_sp_dma"]
        ))
        pi_sp_levels.append({
            "level": int(level, 0),
            "sample_counts": {name: len(rows) for name, rows in sorted(modes.items())},
            "pi_isolated_ticks_median": pi_iso,
            "sp_isolated_ticks_median": sp_iso,
            "mixed_wall_ticks_median": wall_mix,
            "mixed_sp_drain_ticks_median": sp_drain,
            "mixed_pi_tail_ticks_median": pi_tail,
            "combined_isolated_work_over_mixed_wall_ratio": _ratio_pair(
                pi_iso + sp_iso, wall_mix
            ),
        })

    cpu_pi_levels = []
    for level, modes in sorted(
        grouped("CPU_PI_CONTENTION").items(), key=lambda item: int(item[0], 0)
    ):
        if not all(name in modes for name in ("cpu_only", "pi_only", "cpu_plus_pi")):
            continue
        cpu_iso = int(median(
            r["measurements"]["cpu_compute_observed_ticks"] for r in modes["cpu_only"]
        ))
        pi_iso = int(median(
            r["measurements"]["pi_issue_to_observed_completion_ticks"]
            for r in modes["pi_only"]
        ))
        cpu_mix = int(median(
            r["measurements"]["cpu_compute_observed_ticks"]
            for r in modes["cpu_plus_pi"]
        ))
        pi_mix = int(median(
            r["measurements"]["pi_issue_to_observed_completion_ticks"]
            for r in modes["cpu_plus_pi"]
        ))
        wall_mix = int(median(
            r["measurements"]["wall_ticks"] for r in modes["cpu_plus_pi"]
        ))
        cpu_pi_levels.append({
            "level": int(level, 0),
            "sample_counts": {name: len(rows) for name, rows in sorted(modes.items())},
            "cpu_isolated_ticks_median": cpu_iso,
            "pi_isolated_ticks_median": pi_iso,
            "cpu_mixed_ticks_median": cpu_mix,
            "pi_mixed_ticks_median": pi_mix,
            "mixed_wall_ticks_median": wall_mix,
            "cpu_slowdown_ratio": _ratio_pair(cpu_mix, cpu_iso),
            "pi_slowdown_ratio": _ratio_pair(pi_mix, pi_iso),
            "combined_isolated_work_over_mixed_wall_ratio": _ratio_pair(
                cpu_iso + pi_iso, wall_mix
            ),
        })

    cpu_rsp_rows = [
        record for record in usable if record.get("tag") == "CPU_RSP_OVERLAP"
    ]
    cpu_rsp = None
    if cpu_rsp_rows:
        cpu_iso = int(median(
            r["measurements"]["cpu_compute_isolated_ticks"] for r in cpu_rsp_rows
        ))
        rsp_iso = int(median(
            r["measurements"]["rsp_compute_isolated_ticks"] for r in cpu_rsp_rows
        ))
        cpu_mix = int(median(
            r["measurements"]["cpu_compute_during_rsp_ticks"] for r in cpu_rsp_rows
        ))
        rsp_tail = int(median(
            r["measurements"]["rsp_exposed_tail_after_cpu_ticks"] for r in cpu_rsp_rows
        ))
        wall_mix = int(median(
            r["measurements"]["wall_ticks"] for r in cpu_rsp_rows
        ))
        cpu_rsp = {
            "sample_count": len(cpu_rsp_rows),
            "cpu_isolated_ticks_median": cpu_iso,
            "rsp_isolated_ticks_median": rsp_iso,
            "cpu_mixed_ticks_median": cpu_mix,
            "rsp_tail_ticks_median": rsp_tail,
            "mixed_wall_ticks_median": wall_mix,
            "cpu_slowdown_ratio": _ratio_pair(cpu_mix, cpu_iso),
            "combined_isolated_work_over_mixed_wall_ratio": _ratio_pair(
                cpu_iso + rsp_iso, wall_mix
            ),
        }

    return {
        "status": "measured"
        if (rdram_levels or pi_sp_levels or cpu_pi_levels or cpu_rsp)
        else "no_complete_pairs",
        "scheduler_policy_applied": False,
        "rdram_cpu_sp_levels": rdram_levels,
        "pi_sp_levels": pi_sp_levels,
        "cpu_pi_levels": cpu_pi_levels,
        "cpu_rsp": cpu_rsp,
        "scheduler_pair_models": _pairwise_contention_models(
            rdram_levels, pi_sp_levels, cpu_pi_levels
        ),
    }


def _required_plan_work_boundaries(plan: dict[str, Any]) -> dict[str, str]:
    boundaries: dict[str, str] = {}
    nodes = plan.get("nodes", [])
    for event_kind in EVENT_FEATURES:
        event_nodes = [node for node in nodes if node.get("event_kind") == event_kind]
        if not event_nodes:
            continue
        values = {
            node.get("attributes", {}).get("tensor64.work_boundary")
            for node in event_nodes
        }
        if None in values:
            raise CalibrationError(
                f"{event_kind} plan node is missing an explicit work boundary"
            )
        if len(values) != 1:
            raise CalibrationError(
                f"{event_kind} plan must declare exactly one work boundary"
            )
        boundary = next(iter(values))
        if boundary not in EVENT_WORK_BOUNDARIES[event_kind]:
            raise CalibrationError(
                f"{event_kind} plan declares an unsupported work boundary"
            )
        boundaries[event_kind] = boundary
    return boundaries


def build_cost_calibration(
    *, plan: dict[str, Any], records: list[dict[str, Any]]
) -> dict[str, Any]:
    """Fit available direct primitive records for one candidate's profile.

    The result remains `incomplete` until every event type used by the plan has
    enough direct samples. It never fills missing costs from Ares or composed
    layer timings.
    """
    lineage = plan.get("lineage", {})
    expected_profile = lineage.get("hardware_profile_id")
    expected_revision = lineage.get("calibration_revision")
    if not isinstance(expected_profile, str) or not isinstance(expected_revision, str):
        raise CalibrationError("plan lacks hardware profile or calibration revision")

    primitive_records = [
        record for record in records if record.get("tag") == COST_PRIMITIVE_TAG
    ]
    plan_profile_binding = lineage.get("profile_binding_status")
    if primitive_records and plan_profile_binding != RUNTIME_PROFILE_BINDING:
        raise CalibrationError(
            "candidate plan hardware profile is not bound to a runtime capture"
        )
    excluded_tags: dict[str, int] = {}
    for record in records:
        if record.get("tag") != COST_PRIMITIVE_TAG:
            tag = record.get("tag")
            label = tag if isinstance(tag, str) and tag else "<missing>"
            excluded_tags[label] = excluded_tags.get(label, 0) + 1

    observations = [
        observation_from_measurement(record) for record in primitive_records
    ]
    sample_ids = [item["sample_id"] for item in observations]
    if len(sample_ids) != len(set(sample_ids)):
        raise CalibrationError("primitive records contain duplicate stable sample IDs")
    for observation in observations:
        if observation["hardware_profile_id"] != expected_profile:
            raise CalibrationError("cost observations mix hardware profiles")
        if observation["calibration_revision"] != expected_revision:
            raise CalibrationError("cost observations mix calibration revisions")

    required_boundaries = _required_plan_work_boundaries(plan)
    grouped: dict[str, list[dict[str, Any]]] = {event: [] for event in EVENT_FEATURES}
    incompatible_boundaries: dict[str, int] = {}
    not_in_plan: dict[str, int] = {}
    for observation in observations:
        event_kind = observation["event_kind"]
        if event_kind not in required_boundaries:
            not_in_plan[event_kind] = not_in_plan.get(event_kind, 0) + 1
            continue
        if observation.get("work_boundary") != required_boundaries[event_kind]:
            incompatible_boundaries[event_kind] = incompatible_boundaries.get(event_kind, 0) + 1
            continue
        grouped[event_kind].append(observation)

    models: dict[str, Any] = {}
    missing: dict[str, str] = {}
    for event_kind in EVENT_FEATURES:
        try:
            models[event_kind] = _fit_cost_model(event_kind, grouped[event_kind])
        except CalibrationError as exc:
            missing[event_kind] = str(exc)

    tick_rates = {record.get("ticks_per_second") for record in primitive_records}
    if primitive_records and (
        len(tick_rates) != 1
        or not all(
            isinstance(x, int) and not isinstance(x, bool) and x > 0
            for x in tick_rates
        )
    ):
        raise CalibrationError("primitive records disagree on ticks_per_second")
    ticks_per_second = next(iter(tick_rates)) if tick_rates else None
    return {
        "artifact_kind": CALIBRATION_KIND,
        "schema_version": CALIBRATION_SCHEMA_VERSION,
        "status": "calibrated" if not missing else "incomplete",
        "source_kind": "physical",
        "clock_domain": PHYSICAL_CLOCK_DOMAIN,
        "profile_binding_status": (
            RUNTIME_PROFILE_BINDING
            if primitive_records and plan_profile_binding == RUNTIME_PROFILE_BINDING
            else "not_established"
        ),
        "hardware_profile_id": expected_profile,
        "calibration_revision": expected_revision,
        "ticks_per_second": ticks_per_second,
        "observations": sorted(observations, key=lambda item: item["sample_id"]),
        "contention_evidence": summarize_contention_evidence(records),
        "excluded_evidence": {
            "record_count": (
                sum(excluded_tags.values())
                + sum(incompatible_boundaries.values())
                + sum(not_in_plan.values())
            ),
            "tag_counts": dict(sorted(excluded_tags.items())),
            "incompatible_work_boundary_counts": dict(sorted(incompatible_boundaries.items())),
            "event_not_in_plan_counts": dict(sorted(not_in_plan.items())),
            "fit_policy": (
                "only_direct_physical_cost_primitives_with_exact_plan_work_boundaries_fit_node_costs"
            ),
        },
        "models": models,
        "missing_models": missing,
    }


def _validate_excluded_observation_accounting(
    *,
    calibration: dict[str, Any],
    plan: dict[str, Any],
    by_sample_id: dict[str, dict[str, Any]],
    used_sample_ids: set[str],
) -> None:
    """Fail closed unless retained-but-excluded observations match their counts.

    build_cost_calibration retains primitive observations whose event kind is
    absent from the plan or whose work boundary matches no plan primitive and
    records those rows under excluded_evidence. They are accepted here only when
    excluded_evidence accounts for every unused observation with an exactly
    matching count; any other unused or omitted observation is rejected.
    """
    required_boundaries = _required_plan_work_boundaries(plan)
    observed_incompatible: dict[str, int] = {}
    observed_not_in_plan: dict[str, int] = {}
    for sample_id, observation in by_sample_id.items():
        if sample_id in used_sample_ids:
            continue
        event_kind = observation["event_kind"]
        if event_kind not in required_boundaries:
            observed_not_in_plan[event_kind] = observed_not_in_plan.get(event_kind, 0) + 1
        elif observation.get("work_boundary") != required_boundaries[event_kind]:
            observed_incompatible[event_kind] = (
                observed_incompatible.get(event_kind, 0) + 1
            )
        else:
            raise CalibrationError(
                "calibration contains unused or omitted primitive observations"
            )
    excluded = calibration.get("excluded_evidence")
    if not isinstance(excluded, dict):
        raise CalibrationError("calibration excluded_evidence must be an object")
    expected_policy = (
        "only_direct_physical_cost_primitives_with_exact_plan_work_boundaries_fit_node_costs"
    )
    if excluded.get("fit_policy") != expected_policy:
        raise CalibrationError("calibration excluded_evidence has invalid fit policy")

    count_groups: dict[str, dict[str, int]] = {}
    for key in (
        "tag_counts",
        "incompatible_work_boundary_counts",
        "event_not_in_plan_counts",
    ):
        counts = excluded.get(key)
        if not isinstance(counts, dict):
            raise CalibrationError(f"excluded_evidence {key} must be an object")
        for label, count in counts.items():
            if (
                not isinstance(label, str)
                or not label
                or not isinstance(count, int)
                or isinstance(count, bool)
                or count <= 0
            ):
                raise CalibrationError(f"excluded_evidence {key} has invalid count")
        count_groups[key] = counts

    recorded_incompatible = count_groups["incompatible_work_boundary_counts"]
    recorded_not_in_plan = count_groups["event_not_in_plan_counts"]
    expected_total = sum(
        count for group in count_groups.values() for count in group.values()
    )
    recorded_total = excluded.get("record_count")
    if (
        not isinstance(recorded_total, int)
        or isinstance(recorded_total, bool)
        or recorded_total != expected_total
    ):
        raise CalibrationError("excluded_evidence record_count does not match its counts")
    for label, observed, recorded in (
        ("incompatible_work_boundary", observed_incompatible, recorded_incompatible),
        ("event_not_in_plan", observed_not_in_plan, recorded_not_in_plan),
    ):
        for event_kind in sorted(set(observed) | set(recorded)):
            observed_count = observed.get(event_kind, 0)
            recorded_count = recorded.get(event_kind, 0)
            if observed_count != recorded_count:
                raise CalibrationError(
                    f"excluded observation accounting mismatch for {label} "
                    f"'{event_kind}': observed {observed_count} unused rows, "
                    f"excluded_evidence records {recorded_count}"
                )


def validate_cost_calibration(
    calibration: dict[str, Any], *, plan: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    """Validate profile binding, evidence provenance, fit reproducibility, and coverage."""
    if calibration.get("artifact_kind") != CALIBRATION_KIND:
        raise CalibrationError("unsupported calibration artifact kind")
    if calibration.get("schema_version") != CALIBRATION_SCHEMA_VERSION:
        raise CalibrationError("unsupported calibration schema version")
    if calibration.get("status") != "calibrated":
        raise CalibrationError("cost calibration is incomplete")
    if calibration.get("source_kind") != "physical":
        raise CalibrationError("only physical measurements can calibrate N64 predictions")
    if calibration.get("clock_domain") != PHYSICAL_CLOCK_DOMAIN:
        raise CalibrationError("calibration uses the wrong clock domain")
    if calibration.get("profile_binding_status") != RUNTIME_PROFILE_BINDING:
        raise CalibrationError("calibration profile is not bound to a runtime capture")
    if plan.get("lineage", {}).get("profile_binding_status") != RUNTIME_PROFILE_BINDING:
        raise CalibrationError("candidate plan profile is not bound to a runtime capture")
    if calibration.get("hardware_profile_id") != plan["lineage"].get("hardware_profile_id"):
        raise CalibrationError("calibration hardware profile does not match the candidate plan")
    if calibration.get("calibration_revision") != plan["lineage"].get("calibration_revision"):
        raise CalibrationError("calibration revision does not match the candidate plan")
    _positive_int(calibration.get("ticks_per_second"), "ticks_per_second")

    observations = calibration.get("observations")
    if not isinstance(observations, list) or not observations:
        raise CalibrationError("calibration has no primitive observations")
    by_sample_id: dict[str, dict[str, Any]] = {}
    for item in observations:
        if not isinstance(item, dict):
            raise CalibrationError("calibration observation must be an object")
        for key, expected in (
            ("source_kind", "physical"),
            ("capture_state", "complete"),
            ("clock_domain", PHYSICAL_CLOCK_DOMAIN),
            ("profile_binding_status", RUNTIME_PROFILE_BINDING),
            ("hardware_profile_id", calibration["hardware_profile_id"]),
            ("calibration_revision", calibration["calibration_revision"]),
            ("source_tag", COST_PRIMITIVE_TAG),
        ):
            if item.get(key) != expected:
                raise CalibrationError(f"calibration observation has invalid {key}")
        sample_id = item.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id.startswith("t64:run:v1:"):
            raise CalibrationError("calibration observation is missing its stable sample ID")
        run_id = item.get("run_id")
        event_index = item.get("event_index")
        if (
            not isinstance(run_id, str)
            or not run_id.startswith("t64:run:v1:")
            or not isinstance(event_index, int)
            or isinstance(event_index, bool)
            or event_index < 0
        ):
            raise CalibrationError("calibration observation has invalid run provenance")
        if sample_id != stable_id(
            "run", "cost_primitive", run_id, event_index, item.get("event_kind")
        ):
            raise CalibrationError(
                "calibration observation sample ID does not match its provenance"
            )
        if sample_id in by_sample_id:
            raise CalibrationError("calibration contains duplicate sample IDs")
        for field, prefix in OPTIONAL_LINEAGE_PREFIXES.items():
            value = item.get(field)
            if value is not None and (
                not isinstance(value, str) or not value.startswith(prefix)
            ):
                raise CalibrationError(f"calibration observation has invalid {field}")
        event_kind = item.get("event_kind")
        if event_kind not in EVENT_FEATURES:
            raise CalibrationError("calibration contains an unsupported event kind")
        feature_kind, _ = EVENT_FEATURES[event_kind]
        if item.get("feature_kind") != feature_kind:
            raise CalibrationError(f"{event_kind} observation uses the wrong feature")
        _positive_int(item.get("feature_value"), "feature_value")
        lower = _positive_int(item.get("duration_lower_ticks"), "duration_lower_ticks")
        upper = _positive_int(item.get("duration_upper_ticks"), "duration_upper_ticks")
        if upper < lower:
            raise CalibrationError("observation duration interval is inverted")
        by_sample_id[sample_id] = item

    models = calibration.get("models")
    if not isinstance(models, dict) or set(models) != set(EVENT_FEATURES):
        raise CalibrationError("calibration must contain every required event model")
    validated: dict[str, dict[str, Any]] = {}
    for event_kind, expected_feature in EVENT_FEATURES.items():
        model = models[event_kind]
        if not isinstance(model, dict) or model.get("feature_kind") != expected_feature[0]:
            raise CalibrationError(f"{event_kind} model has the wrong feature")
        sample_ids = model.get("sample_ids")
        if not isinstance(sample_ids, list) or len(set(sample_ids)) != len(sample_ids):
            raise CalibrationError(f"{event_kind} model has invalid sample references")
        selected = []
        for sample_id in sample_ids:
            observation = by_sample_id.get(sample_id)
            if observation is None or observation.get("event_kind") != event_kind:
                raise CalibrationError(f"{event_kind} model references an unrelated sample")
            selected.append(observation)
        expected_model = _fit_cost_model(event_kind, selected)
        if model != expected_model:
            raise CalibrationError(f"{event_kind} fitted model does not match its evidence")
        plan_work_boundary = _required_plan_work_boundaries(plan)[event_kind]
        if model.get("work_boundary") != plan_work_boundary:
            raise CalibrationError(
                f"{event_kind} calibration work boundary does not match the plan"
            )
        if event_kind == "RSP_GEMV_CHUNK" and model.get("kernel_id") != plan["lineage"].get("kernel_id"):
            raise CalibrationError("RSP calibration kernel does not match the candidate kernel")
        validated[event_kind] = model
    used_sample_ids = {
        sample_id
        for model in models.values()
        for sample_id in model["sample_ids"]
    }
    _validate_excluded_observation_accounting(
        calibration=calibration,
        plan=plan,
        by_sample_id=by_sample_id,
        used_sample_ids=used_sample_ids,
    )
    return validated


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, help="Tensor64 Chakra plan JSON")
    parser.add_argument(
        "--records",
        required=True,
        action="append",
        help="normalized measurement JSONL; repeat for scoped capture unions",
    )
    parser.add_argument("--output", required=True, help="cost calibration JSON output")
    args = parser.parse_args(argv)

    plan = load_json(args.plan)
    records = []
    for records_path in args.records:
        with Path(records_path).open(encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise CalibrationError(
                        f"{records_path}: invalid normalized JSONL at line "
                        f"{line_number}: {exc}"
                    ) from exc
                if not isinstance(record, dict):
                    raise CalibrationError(
                        f"{records_path}: normalized JSONL line {line_number} "
                        "must contain an object"
                    )
                records.append(record)

    calibration = build_cost_calibration(plan=plan, records=records)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(calibration, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "status": calibration["status"],
        "hardware_profile_id": calibration["hardware_profile_id"],
        "calibration_revision": calibration["calibration_revision"],
        "observation_count": len(calibration["observations"]),
        "missing_models": calibration["missing_models"],
        "excluded_evidence": calibration["excluded_evidence"],
        "output": str(output),
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
