"""Resource-constrained Tensor64 prediction over Chakra execution plans.

Predictions are written beside, never into, the timing-free Chakra plan. The
production entry point accepts only a complete physical calibration bound to
the exact candidate hardware profile and revision.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from fractions import Fraction
from math import ceil
from pathlib import Path
from typing import Any

from .calibration import (
    CalibrationError,
    EVENT_FEATURES,
    validate_cost_calibration,
)
from .chakra_plan import validate_chakra_plan
from .ids import stable_id
from .manifests import load_json


PREDICTION_SCHEMA_VERSION = 1
PREDICTION_KIND = "tensor64_physical_prediction"


class SchedulerError(ValueError):
    """Raised when a plan or calibrated schedule cannot be predicted."""


def _ceil_fraction(value: Fraction) -> int:
    return -(-value.numerator // value.denominator)


def _floor_fraction(value: Fraction) -> int:
    return value.numerator // value.denominator


def _feature_value(node: dict[str, Any], feature_kind: str) -> int:
    attributes = node.get("attributes", {})
    if feature_kind == "bytes":
        value = attributes.get("tensor64.bytes")
    elif feature_kind == "bytes_rw":
        read = attributes.get("tensor64.bytes_read", 0)
        written = attributes.get("tensor64.bytes_written", 0)
        value = read + written
    elif feature_kind == "macs":
        value = attributes.get("tensor64.mac_count")
    else:
        raise SchedulerError(f"unsupported calibrated feature kind {feature_kind!r}")
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise SchedulerError(
            f"{node.get('event_kind')} node {node.get('plan_node_id')} has no positive {feature_kind}"
        )
    return value


def _transfer_surface_for_node(
    node: dict[str, Any], model: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    surfaces = model.get("surfaces")
    if surfaces is None:
        points = model.get("points")
        if not isinstance(points, list):
            raise SchedulerError(f"{node['event_kind']} transfer surface has no points")
        return points, model["validated_feature_range"]
    dimension_keys = model.get("dimension_keys")
    if not isinstance(dimension_keys, list) or not dimension_keys:
        raise SchedulerError(f"{node['event_kind']} transfer surface lacks dimensions")
    attributes = node.get("attributes", {})
    requested: dict[str, int] = {}
    for key in dimension_keys:
        value = attributes.get(f"tensor64.{key}")
        if not isinstance(value, int) or isinstance(value, bool):
            raise SchedulerError(
                f"{node['event_kind']} node lacks calibrated transfer dimension {key}"
            )
        requested[key] = value
    matches = [
        surface for surface in surfaces
        if surface.get("dimensions") == requested
    ]
    if len(matches) != 1:
        raise SchedulerError(
            f"{node['event_kind']} has no unique physical transfer surface for {requested}"
        )
    surface = matches[0]
    points = surface.get("points")
    feature_range = surface.get("validated_feature_range")
    if not isinstance(points, list) or not isinstance(feature_range, dict):
        raise SchedulerError(f"{node['event_kind']} selected transfer surface is malformed")
    return points, feature_range


def _event_duration_bounds(
    node: dict[str, Any], model: dict[str, Any]
) -> tuple[int, int, int]:
    feature = _feature_value(node, model["feature_kind"])
    if model.get("model_kind") == "piecewise_monotone_transfer_surface_v1":
        points, validated_range = _transfer_surface_for_node(node, model)
    else:
        points = None
        validated_range = model["validated_feature_range"]
    if not validated_range["minimum"] <= feature <= validated_range["maximum"]:
        raise SchedulerError(
            f"{node['event_kind']} feature {feature} is outside the physical calibration range "
            f"[{validated_range['minimum']}, {validated_range['maximum']}]"
        )
    if model.get("model_kind") == "piecewise_monotone_transfer_surface_v1":
        if not isinstance(points, list) or len(points) < 2:
            raise SchedulerError(f"{node['event_kind']} transfer surface has no usable points")
        for point in points:
            if point["feature_value"] == feature:
                estimate_value = Fraction(
                    point["estimate_ticks"]["numerator"],
                    point["estimate_ticks"]["denominator"],
                )
                return (
                    point["lower_ticks"],
                    _ceil_fraction(estimate_value),
                    point["upper_ticks"],
                )
        lower_point = max(
            (point for point in points if point["feature_value"] < feature),
            key=lambda point: point["feature_value"],
        )
        upper_point = min(
            (point for point in points if point["feature_value"] > feature),
            key=lambda point: point["feature_value"],
        )
        x0 = lower_point["feature_value"]
        x1 = upper_point["feature_value"]
        ratio = Fraction(feature - x0, x1 - x0)

        def interp(first: Fraction, second: Fraction) -> Fraction:
            return first + (second - first) * ratio

        lower_value = interp(
            Fraction(lower_point["lower_ticks"]),
            Fraction(upper_point["lower_ticks"]),
        )
        estimate_value = interp(
            Fraction(
                lower_point["estimate_ticks"]["numerator"],
                lower_point["estimate_ticks"]["denominator"],
            ),
            Fraction(
                upper_point["estimate_ticks"]["numerator"],
                upper_point["estimate_ticks"]["denominator"],
            ),
        )
        upper_value = interp(
            Fraction(lower_point["upper_ticks"]),
            Fraction(upper_point["upper_ticks"]),
        )
        return (
            max(1, _floor_fraction(lower_value)),
            max(1, _ceil_fraction(estimate_value)),
            max(1, _ceil_fraction(upper_value)),
        )

    intercept = Fraction(
        model["intercept_ticks"]["numerator"],
        model["intercept_ticks"]["denominator"],
    )
    slope = Fraction(
        model["slope_ticks_per_unit"]["numerator"],
        model["slope_ticks_per_unit"]["denominator"],
    )
    estimate = _ceil_fraction(intercept + slope * feature)
    uncertainty = model["uncertainty_ticks"]
    lower = max(1, estimate - uncertainty)
    upper = estimate + uncertainty
    return lower, estimate, upper


def _contention_group(node: dict[str, Any]) -> str | None:
    value = node.get("attributes", {}).get("tensor64.contention_group")
    return value if isinstance(value, str) and value else None


def _pair_key(first: str, second: str) -> str:
    return "|".join(sorted((first, second)))


def _ratio_fraction(value: dict[str, Any], *, label: str) -> Fraction:
    if not isinstance(value, dict):
        raise SchedulerError(f"{label} must be a rational pair")
    numerator = value.get("numerator")
    denominator = value.get("denominator")
    if (
        not isinstance(numerator, int)
        or isinstance(numerator, bool)
        or numerator <= 0
        or not isinstance(denominator, int)
        or isinstance(denominator, bool)
        or denominator <= 0
    ):
        raise SchedulerError(f"{label} must contain positive integers")
    return Fraction(numerator, denominator)


def _contention_pair_models(calibration: dict[str, Any]) -> dict[str, dict[str, Any]]:
    summary = calibration.get("contention_evidence", {}).get("scheduler_pair_models")
    if not isinstance(summary, dict):
        raise SchedulerError("physical prediction lacks pairwise contention evidence")
    pairs = summary.get("pairs")
    expected = {"cpu|pi_dma", "cpu|sp_dma", "pi_dma|sp_dma"}
    if not isinstance(pairs, dict) or set(pairs) != expected:
        raise SchedulerError("pairwise contention evidence has incomplete resource coverage")
    allowed_policies = {
        "physical_serialize",
        "physical_concurrent_slowdown",
        "conservative_serialize_partial_overlap_unmodeled",
        "conservative_serialize_unmeasured",
    }
    allowed_evidence = {"physical_measured", "unmeasured"}
    for key, model in pairs.items():
        if not isinstance(model, dict) or model.get("policy") not in allowed_policies:
            raise SchedulerError(f"contention pair {key} has an unsupported policy")
        evidence_status = model.get("evidence_status")
        if evidence_status not in allowed_evidence:
            raise SchedulerError(f"contention pair {key} has invalid evidence status")
        policy = model["policy"]
        if policy.startswith("physical_") and evidence_status != "physical_measured":
            raise SchedulerError(f"contention pair {key} claims physical policy without evidence")
        if policy == "conservative_serialize_unmeasured" and evidence_status != "unmeasured":
            raise SchedulerError(f"contention pair {key} has inconsistent unmeasured policy")
        if (
            policy == "conservative_serialize_partial_overlap_unmodeled"
            and evidence_status != "physical_measured"
        ):
            raise SchedulerError(f"contention pair {key} has partial policy without measurements")
        resources = model.get("resources")
        if not isinstance(resources, list) or len(resources) != 2:
            raise SchedulerError(f"contention pair {key} has invalid resources")
        if _pair_key(resources[0], resources[1]) != key:
            raise SchedulerError(f"contention pair {key} resource identity is inconsistent")
        if model["policy"] == "physical_concurrent_slowdown":
            estimate = model.get("duration_multiplier_estimate")
            upper = model.get("duration_multiplier_upper")
            if not isinstance(estimate, dict) or not isinstance(upper, dict):
                raise SchedulerError(f"contention pair {key} lacks slowdown intervals")
            for resource in resources:
                center = _ratio_fraction(
                    estimate.get(resource), label=f"{key} {resource} estimate multiplier"
                )
                high = _ratio_fraction(
                    upper.get(resource), label=f"{key} {resource} upper multiplier"
                )
                if center < 1 or high < center:
                    raise SchedulerError(f"contention pair {key} has invalid slowdown bounds")
    return pairs


def _contention_calibration_status(
    contention_pairs: dict[str, dict[str, Any]]
) -> str:
    measured = sum(
        pair.get("evidence_status") == "physical_measured"
        for pair in contention_pairs.values()
    )
    fully_modeled = all(
        pair.get("evidence_status") == "physical_measured"
        and pair.get("policy") in {"physical_serialize", "physical_concurrent_slowdown"}
        for pair in contention_pairs.values()
    )
    if fully_modeled:
        return "physical_validated"
    if measured:
        return "partial_physical_pairwise"
    return "no_physical_pairwise_evidence"


def _nodes_conflict(
    first: dict[str, Any],
    second: dict[str, Any],
    contention_pairs: dict[str, dict[str, Any]] | None,
) -> bool:
    if first["resource_id"] == second["resource_id"]:
        return True
    first_group = _contention_group(first)
    second_group = _contention_group(second)
    if first_group is None or first_group != second_group:
        return False
    if contention_pairs is None:
        return True
    pair = contention_pairs.get(_pair_key(first["resource_id"], second["resource_id"]))
    return not (
        isinstance(pair, dict)
        and pair.get("policy") == "physical_concurrent_slowdown"
    )


def _contention_duration_multiplier(
    resource_id: str,
    contention_pairs: dict[str, dict[str, Any]],
    multiplier_field: str,
) -> Fraction:
    multiplier = Fraction(1, 1)
    for pair in contention_pairs.values():
        if (
            pair.get("policy") != "physical_concurrent_slowdown"
            or resource_id not in pair.get("resources", [])
        ):
            continue
        multiplier = max(
            multiplier,
            _ratio_fraction(
                pair[multiplier_field][resource_id],
                label=f"{resource_id} {multiplier_field}",
            ),
        )
    return multiplier


def _node_locks(
    node: dict[str, Any], *, pairwise_contention: bool
) -> tuple[str, ...]:
    locks = [f"resource:{node['resource_id']}"]
    contention_group = _contention_group(node)
    if contention_group and not pairwise_contention:
        locks.append(f"contention:{contention_group}")
    return tuple(locks)


def _schedule_once(
    plan: dict[str, Any],
    durations: dict[str, int],
    *,
    contention_pairs: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Deterministic work-conserving list scheduler, also used by unit tests."""
    nodes = plan["nodes"]
    by_id = {node["plan_node_id"]: node for node in nodes}
    indegree = {node_id: 0 for node_id in by_id}
    children: dict[str, list[str]] = defaultdict(list)
    for node in nodes:
        for predecessor in (*node.get("data_deps", []), *node.get("ctrl_deps", [])):
            if predecessor not in by_id:
                raise SchedulerError(f"plan contains unknown dependency {predecessor}")
            indegree[node["plan_node_id"]] += 1
            children[predecessor].append(node["plan_node_id"])

    order = {node["plan_node_id"]: node["chakra_node_id"] for node in nodes}
    ready = {node_id for node_id, degree in indegree.items() if degree == 0}
    pending = set(by_id)
    active: dict[str, dict[str, Any]] = {}
    finish_ticks: dict[str, int] = {}
    scheduled: dict[str, dict[str, Any]] = {}
    now = 0

    while pending or active:
        completing = sorted(
            (node_id for node_id, task in active.items() if task["end_ticks"] == now),
            key=order.__getitem__,
        )
        for node_id in completing:
            active.pop(node_id)
            finish_ticks[node_id] = now
            for successor in children[node_id]:
                indegree[successor] -= 1
                if indegree[successor] == 0:
                    ready.add(successor)

        launched = False
        for node_id in sorted(tuple(ready), key=order.__getitem__):
            node = by_id[node_id]
            locks = _node_locks(
                node, pairwise_contention=contention_pairs is not None
            )
            if any(
                _nodes_conflict(node, by_id[active_id], contention_pairs)
                for active_id in active
            ):
                continue
            dependencies = sorted(
                (*node.get("data_deps", []), *node.get("ctrl_deps", [])),
                key=order.__getitem__,
            )
            dependency_end = max((finish_ticks[item] for item in dependencies), default=0)
            start = max(now, dependency_end)
            causes = [
                item for item in dependencies
                if finish_ticks[item] == dependency_end and dependency_end == start
            ]
            for prior_id, prior_timing in scheduled.items():
                if (
                    prior_timing["end_ticks"] == start
                    and prior_id not in causes
                    and _nodes_conflict(node, by_id[prior_id], contention_pairs)
                ):
                    causes.append(prior_id)
            duration = durations.get(node_id)
            if not isinstance(duration, int) or isinstance(duration, bool) or duration <= 0:
                raise SchedulerError(f"node {node_id} has no positive calibrated duration")
            end = start + duration
            scheduled[node_id] = {
                "start_ticks": start,
                "duration_ticks": duration,
                "end_ticks": end,
                "start_causes": sorted(causes, key=order.__getitem__),
                "locks": list(locks),
                "contention_group": _contention_group(node),
            }
            active[node_id] = {"end_ticks": end}
            ready.remove(node_id)
            pending.remove(node_id)
            launched = True

        if launched:
            continue
        if not active:
            if pending:
                raise SchedulerError(
                    "plan has an unschedulable dependency or resource deadlock"
                )
            break
        now = min(task["end_ticks"] for task in active.values())

    # The work loop stops once every node has launched, which can leave the
    # final batch active. Their scheduled end times still bound wall time and
    # must participate in both the makespan and critical-path calculation.
    finish_ticks.update({
        node_id: timing["end_ticks"] for node_id, timing in scheduled.items()
    })
    makespan = max(finish_ticks.values(), default=0)
    resource_busy: dict[str, int] = defaultdict(int)
    contention_intervals: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for node in nodes:
        timing = scheduled[node["plan_node_id"]]
        resource_busy[node["resource_id"]] += timing["duration_ticks"]
        group = _contention_group(node)
        if group:
            contention_intervals[group].append(
                (timing["start_ticks"], timing["end_ticks"])
            )
    contention_busy: dict[str, int] = {}
    for group, intervals in contention_intervals.items():
        merged: list[list[int]] = []
        for start, end in sorted(intervals):
            if not merged or start > merged[-1][1]:
                merged.append([start, end])
            else:
                merged[-1][1] = max(merged[-1][1], end)
        contention_busy[group] = sum(end - start for start, end in merged)

    terminal = plan.get("terminal_node_id")
    if terminal not in scheduled:
        terminal = min(
            (node_id for node_id in scheduled if not children[node_id]),
            key=order.__getitem__,
        )
    critical_path: list[str] = []
    current: str | None = terminal
    while current is not None:
        critical_path.append(current)
        causes = scheduled[current]["start_causes"]
        if not causes:
            break
        current = min(causes, key=lambda node_id: (-finish_ticks[node_id], order[node_id]))
    critical_path.reverse()

    return {
        "makespan_ticks": makespan,
        "nodes": scheduled,
        "resource_busy_ticks": dict(sorted(resource_busy.items())),
        "contention_busy_ticks": dict(sorted(contention_busy.items())),
        "critical_path": critical_path,
    }


def _contention_overlap_participants(
    plan: dict[str, Any],
    schedule: dict[str, Any],
    contention_pairs: dict[str, dict[str, Any]],
) -> set[str]:
    participants: set[str] = set()
    nodes = plan["nodes"]
    for pair in contention_pairs.values():
        if pair.get("policy") != "physical_concurrent_slowdown":
            continue
        first_resource, second_resource = pair["resources"]
        first_nodes = [node for node in nodes if node["resource_id"] == first_resource]
        second_nodes = [node for node in nodes if node["resource_id"] == second_resource]
        for first in first_nodes:
            first_group = _contention_group(first)
            if first_group is None:
                continue
            first_timing = schedule["nodes"][first["plan_node_id"]]
            for second in second_nodes:
                if _contention_group(second) != first_group:
                    continue
                second_timing = schedule["nodes"][second["plan_node_id"]]
                if (
                    first_timing["start_ticks"] < second_timing["end_ticks"]
                    and second_timing["start_ticks"] < first_timing["end_ticks"]
                ):
                    participants.add(first["plan_node_id"])
                    participants.add(second["plan_node_id"])
    return participants


def _schedule_with_contention_slowdown(
    plan: dict[str, Any],
    base_durations: dict[str, int],
    contention_pairs: dict[str, dict[str, Any]],
    *,
    multiplier_field: str | None,
) -> dict[str, Any]:
    order = {node["plan_node_id"]: node["chakra_node_id"] for node in plan["nodes"]}
    affected: set[str] = set()
    max_iterations = len(plan["nodes"]) + 1
    for _ in range(max_iterations):
        durations: dict[str, int] = {}
        for node in plan["nodes"]:
            node_id = node["plan_node_id"]
            duration = base_durations[node_id]
            if multiplier_field is not None and node_id in affected:
                multiplier = _contention_duration_multiplier(
                    node["resource_id"], contention_pairs, multiplier_field
                )
                duration = _ceil_fraction(Fraction(duration) * multiplier)
            durations[node_id] = duration
        schedule = _schedule_once(
            plan, durations, contention_pairs=contention_pairs
        )
        schedule["contention_slowdown_plan_node_ids"] = sorted(
            affected, key=order.__getitem__
        )
        if multiplier_field is None:
            return schedule
        discovered = _contention_overlap_participants(
            plan, schedule, contention_pairs
        )
        expanded = affected | discovered
        if expanded == affected:
            return schedule
        affected = expanded
    raise SchedulerError("pairwise contention slowdown schedule did not converge")


def predict_plan(plan: dict[str, Any], calibration: dict[str, Any]) -> dict[str, Any]:
    """Predict node timing and wall critical path from physical cost fits."""
    try:
        validate_chakra_plan(plan)
    except ValueError as exc:
        raise SchedulerError(f"invalid Chakra plan: {exc}") from exc
    try:
        models = validate_cost_calibration(calibration, plan=plan)
    except CalibrationError as exc:
        raise SchedulerError(f"physical prediction unavailable: {exc}") from exc

    contention_pairs = _contention_pair_models(calibration)
    duration_bounds: dict[str, tuple[int, int, int]] = {}
    for node in plan["nodes"]:
        model = models.get(node["event_kind"])
        if model is None:
            raise SchedulerError(f"no physical cost model for {node['event_kind']}")
        duration_bounds[node["plan_node_id"]] = _event_duration_bounds(node, model)

    low_schedule = _schedule_with_contention_slowdown(
        plan,
        {node_id: bounds[0] for node_id, bounds in duration_bounds.items()},
        contention_pairs,
        multiplier_field=None,
    )
    center_schedule = _schedule_with_contention_slowdown(
        plan,
        {node_id: bounds[1] for node_id, bounds in duration_bounds.items()},
        contention_pairs,
        multiplier_field="duration_multiplier_estimate",
    )
    high_schedule = _schedule_with_contention_slowdown(
        plan,
        {node_id: bounds[2] for node_id, bounds in duration_bounds.items()},
        contention_pairs,
        multiplier_field="duration_multiplier_upper",
    )

    predicted_nodes = []
    for node in plan["nodes"]:
        node_id = node["plan_node_id"]
        lower = low_schedule["nodes"][node_id]
        center = center_schedule["nodes"][node_id]
        upper = high_schedule["nodes"][node_id]
        predicted_nodes.append({
            "plan_node_id": node_id,
            "chakra_node_id": node["chakra_node_id"],
            "event_kind": node["event_kind"],
            "resource_id": node["resource_id"],
            "start_ticks": {
                "lower": min(lower["start_ticks"], center["start_ticks"], upper["start_ticks"]),
                "estimate": center["start_ticks"],
                "upper": max(lower["start_ticks"], center["start_ticks"], upper["start_ticks"]),
            },
            "duration_ticks": {
                "lower": lower["duration_ticks"],
                "estimate": center["duration_ticks"],
                "upper": upper["duration_ticks"],
            },
            "end_ticks": {
                "lower": min(lower["end_ticks"], center["end_ticks"], upper["end_ticks"]),
                "estimate": center["end_ticks"],
                "upper": max(lower["end_ticks"], center["end_ticks"], upper["end_ticks"]),
            },
            "start_causes": center["start_causes"],
            "locks": center["locks"],
        })

    lineage = plan["lineage"]
    return {
        "artifact_kind": PREDICTION_KIND,
        "prediction_schema_version": PREDICTION_SCHEMA_VERSION,
        "prediction_id": stable_id(
            "prediction", plan["plan_id"], calibration["calibration_revision"]
        ),
        "prediction_status": "provisional_physical_cost_prediction",
        "source_kind": "physical_calibration",
        "clock_domain": calibration["clock_domain"],
        "ticks_per_second": calibration["ticks_per_second"],
        "plan_id": plan["plan_id"],
        "lineage": {
            key: lineage[key]
            for key in (
                "model_revision_id", "semantic_op_id", "layout_id", "candidate_id",
                "mapping_id", "kernel_id", "hardware_profile_id", "calibration_revision",
            )
        },
        "calibration_status": "physical_primitive_costs_complete_profile_bound",
        "schedule_model": {
            "resource_policy": "exclusive_nonpreemptive_per_resource",
            "contention_policy": (
                "pairwise_physical_overlap_with_conservative_serialization_fallback"
            ),
            "contention_calibration_status": _contention_calibration_status(
                contention_pairs
            ),
            "contention_pair_models": contention_pairs,
            "contention_slowdown_application": (
                "fixed_point_only_for_nodes_with_scheduled_physical_overlap"
            ),
            "estimate_slowdown_plan_node_ids": center_schedule[
                "contention_slowdown_plan_node_ids"
            ],
            "upper_slowdown_plan_node_ids": high_schedule[
                "contention_slowdown_plan_node_ids"
            ],
            "uncertainty_scope": (
                "fit_residual_cp0_interval_and_pairwise_contention_slowdown"
            ),
        },
        "calibration_sample_counts": {
            event_kind: model["sample_count"] for event_kind, model in sorted(models.items())
        },
        "wall_time_ticks": {
            "lower": min(low_schedule["makespan_ticks"], center_schedule["makespan_ticks"], high_schedule["makespan_ticks"]),
            "estimate": center_schedule["makespan_ticks"],
            "upper": max(low_schedule["makespan_ticks"], center_schedule["makespan_ticks"], high_schedule["makespan_ticks"]),
        },
        "critical_path_plan_node_ids": center_schedule["critical_path"],
        "resource_busy_ticks": center_schedule["resource_busy_ticks"],
        "contention_busy_ticks": center_schedule["contention_busy_ticks"],
        "nodes": predicted_nodes,
    }


def compare_predictions(first: dict[str, Any], second: dict[str, Any]) -> dict[str, Any]:
    """Compare latency intervals; return unresolved when they overlap."""
    for field in ("hardware_profile_id", "calibration_revision"):
        if first.get("lineage", {}).get(field) != second.get("lineage", {}).get(field):
            raise SchedulerError(f"cannot compare predictions across {field}")
    a = first["wall_time_ticks"]
    b = second["wall_time_ticks"]
    contention_is_validated = all(
        item.get("schedule_model", {}).get("contention_calibration_status")
        == "physical_validated"
        for item in (first, second)
    )
    if not contention_is_validated:
        winner = None
        status = "unresolved_contention_model_not_calibrated"
    elif a["upper"] < b["lower"]:
        winner = first["lineage"]["candidate_id"]
        status = "first_candidate_faster_with_separated_intervals"
    elif b["upper"] < a["lower"]:
        winner = second["lineage"]["candidate_id"]
        status = "second_candidate_faster_with_separated_intervals"
    else:
        winner = None
        status = "unresolved_intervals_overlap"
    return {
        "first_candidate_id": first["lineage"]["candidate_id"],
        "second_candidate_id": second["lineage"]["candidate_id"],
        "status": status,
        "winner_candidate_id": winner,
        "first_wall_time_ticks": a,
        "second_wall_time_ticks": b,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, help="Tensor64 Chakra plan JSON")
    parser.add_argument("--calibration", required=True, help="physical cost calibration JSON")
    parser.add_argument("--output", required=True, help="prediction JSON output path")
    args = parser.parse_args(argv)
    plan = load_json(args.plan)
    calibration = load_json(args.calibration)
    prediction = predict_plan(plan, calibration)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(prediction, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "prediction_id": prediction["prediction_id"],
        "candidate_id": prediction["lineage"]["candidate_id"],
        "wall_time_ticks": prediction["wall_time_ticks"],
        "output": str(output),
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
