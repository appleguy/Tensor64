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


def _event_duration_bounds(
    node: dict[str, Any], model: dict[str, Any]
) -> tuple[int, int, int]:
    feature = _feature_value(node, model["feature_kind"])
    validated_range = model["validated_feature_range"]
    if not validated_range["minimum"] <= feature <= validated_range["maximum"]:
        raise SchedulerError(
            f"{node['event_kind']} feature {feature} is outside the physical calibration range "
            f"[{validated_range['minimum']}, {validated_range['maximum']}]"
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


def _node_locks(node: dict[str, Any]) -> tuple[str, ...]:
    locks = [f"resource:{node['resource_id']}"]
    contention_group = node.get("attributes", {}).get("tensor64.contention_group")
    if contention_group:
        locks.append(f"contention:{contention_group}")
    return tuple(locks)


def _schedule_once(
    plan: dict[str, Any], durations: dict[str, int]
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
    lock_owner: dict[str, str] = {}
    last_lock_owner: dict[str, str] = {}
    finish_ticks: dict[str, int] = {}
    scheduled: dict[str, dict[str, Any]] = {}
    now = 0

    while pending or active:
        completing = sorted(
            (node_id for node_id, task in active.items() if task["end_ticks"] == now),
            key=order.__getitem__,
        )
        for node_id in completing:
            task = active.pop(node_id)
            finish_ticks[node_id] = now
            for lock in task["locks"]:
                lock_owner.pop(lock, None)
                last_lock_owner[lock] = node_id
            for successor in children[node_id]:
                indegree[successor] -= 1
                if indegree[successor] == 0:
                    ready.add(successor)

        launched = False
        for node_id in sorted(tuple(ready), key=order.__getitem__):
            node = by_id[node_id]
            locks = _node_locks(node)
            if any(lock in lock_owner for lock in locks):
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
            for lock in locks:
                prior_owner = last_lock_owner.get(lock)
                if (
                    prior_owner is not None
                    and finish_ticks.get(prior_owner) == start
                    and prior_owner not in causes
                ):
                    causes.append(prior_owner)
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
            }
            for lock in locks:
                lock_owner[lock] = node_id
            active[node_id] = {"end_ticks": end, "locks": locks}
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
    contention_busy: dict[str, int] = defaultdict(int)
    for node in nodes:
        timing = scheduled[node["plan_node_id"]]
        resource_busy[node["resource_id"]] += timing["duration_ticks"]
        for lock in timing["locks"]:
            if lock.startswith("contention:"):
                contention_busy[lock.removeprefix("contention:")] += timing["duration_ticks"]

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

    duration_bounds: dict[str, tuple[int, int, int]] = {}
    for node in plan["nodes"]:
        model = models.get(node["event_kind"])
        if model is None:
            raise SchedulerError(f"no physical cost model for {node['event_kind']}")
        duration_bounds[node["plan_node_id"]] = _event_duration_bounds(node, model)

    low_schedule = _schedule_once(
        plan, {node_id: bounds[0] for node_id, bounds in duration_bounds.items()}
    )
    center_schedule = _schedule_once(
        plan, {node_id: bounds[1] for node_id, bounds in duration_bounds.items()}
    )
    high_schedule = _schedule_once(
        plan, {node_id: bounds[2] for node_id, bounds in duration_bounds.items()}
    )

    predicted_nodes = []
    for node in plan["nodes"]:
        node_id = node["plan_node_id"]
        lower = low_schedule["nodes"][node_id]
        center = center_schedule["nodes"][node_id]
        upper = high_schedule["nodes"][node_id]
        bounds = duration_bounds[node_id]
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
            "duration_ticks": {"lower": bounds[0], "estimate": bounds[1], "upper": bounds[2]},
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
            "contention_policy": "exclusive_serialization_proxy",
            "contention_calibration_status": "pending_physical_measurements",
            "uncertainty_scope": "fit_residual_and_cp0_interval_only",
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
