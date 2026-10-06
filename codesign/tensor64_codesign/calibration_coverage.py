"""Report physical calibration coverage over a timing-free Tensor64 Chakra plan."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from .calibration import EVENT_FEATURES, validate_cost_calibration
from .manifests import load_json


COVERAGE_SCHEMA_VERSION = 1
COVERAGE_KIND = "tensor64_calibration_coverage"


class CalibrationCoverageError(ValueError):
    """Raised when plan/calibration coverage cannot be evaluated."""


def _validate_json_plan_shape(plan: dict[str, Any]) -> None:
    if not isinstance(plan, dict):
        raise CalibrationCoverageError("plan must be a JSON object")
    plan_id = plan.get("plan_id")
    if not isinstance(plan_id, str) or not plan_id.startswith("t64:plan:v1:"):
        raise CalibrationCoverageError("plan is missing a stable plan_id")
    lineage = plan.get("lineage")
    if not isinstance(lineage, dict):
        raise CalibrationCoverageError("plan is missing lineage")
    nodes = plan.get("nodes")
    if not isinstance(nodes, list) or not nodes:
        raise CalibrationCoverageError("plan has no nodes")
    seen = set()
    for node in nodes:
        if not isinstance(node, dict):
            raise CalibrationCoverageError("plan node must be an object")
        node_id = node.get("plan_node_id")
        if (
            not isinstance(node_id, str)
            or not node_id.startswith("t64:plan_node:v1:")
            or node_id in seen
        ):
            raise CalibrationCoverageError("plan has an invalid/duplicate plan_node_id")
        seen.add(node_id)
        if not isinstance(node.get("event_kind"), str):
            raise CalibrationCoverageError(f"plan node {node_id} lacks event_kind")


def _feature_value(node: dict[str, Any], feature_kind: str) -> int:
    attrs = node.get("attributes", {})
    if feature_kind == "bytes":
        value = attrs.get("tensor64.bytes")
    elif feature_kind == "bytes_rw":
        value = attrs.get("tensor64.bytes_read", 0) + attrs.get("tensor64.bytes_written", 0)
    elif feature_kind == "macs":
        value = attrs.get("tensor64.mac_count")
    else:
        raise CalibrationCoverageError(f"unsupported feature kind {feature_kind!r}")
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise CalibrationCoverageError(
            f"{node.get('event_kind')} node {node.get('plan_node_id')} "
            f"has no positive {feature_kind}"
        )
    return value


def calibration_coverage(
    plan: dict[str, Any], calibration: dict[str, Any]
) -> dict[str, Any]:
    _validate_json_plan_shape(plan)
    models = validate_cost_calibration(calibration, plan=plan)

    nodes: list[dict[str, Any]] = []
    by_event: dict[str, dict[str, Any]] = {}
    features_by_event: dict[str, list[int]] = defaultdict(list)
    in_range = 0
    out_of_range = 0

    for node in plan["nodes"]:
        event_kind = node.get("event_kind")
        model = models.get(event_kind)
        if model is None:
            raise CalibrationCoverageError(
                f"plan node {node.get('plan_node_id')} has unsupported event kind {event_kind!r}"
            )
        feature_kind = model["feature_kind"]
        feature = _feature_value(node, feature_kind)
        validated = model["validated_feature_range"]
        covered = validated["minimum"] <= feature <= validated["maximum"]
        if covered:
            in_range += 1
        else:
            out_of_range += 1
        features_by_event[event_kind].append(feature)
        nodes.append({
            "plan_node_id": node["plan_node_id"],
            "event_kind": event_kind,
            "feature_kind": feature_kind,
            "feature_value": feature,
            "validated_feature_range": dict(validated),
            "status": "in_range" if covered else "out_of_range",
            "distance_below_minimum": max(0, validated["minimum"] - feature),
            "distance_above_maximum": max(0, feature - validated["maximum"]),
        })

    for event_kind, features in sorted(features_by_event.items()):
        model = models[event_kind]
        validated = model["validated_feature_range"]
        required_min = min(features)
        required_max = max(features)
        by_event[event_kind] = {
            "feature_kind": model["feature_kind"],
            "plan_node_count": len(features),
            "required_feature_range": {"minimum": required_min, "maximum": required_max},
            "validated_feature_range": dict(validated),
            "fully_covered": (
                validated["minimum"] <= required_min
                and required_max <= validated["maximum"]
            ),
            "additional_lower_coverage_needed": max(0, validated["minimum"] - required_min),
            "additional_upper_coverage_needed": max(0, required_max - validated["maximum"]),
        }

    return {
        "schema_version": COVERAGE_SCHEMA_VERSION,
        "artifact_kind": COVERAGE_KIND,
        "plan_id": plan["plan_id"],
        "hardware_profile_id": calibration["hardware_profile_id"],
        "calibration_revision": calibration["calibration_revision"],
        "calibration_status": calibration["status"],
        "summary": {
            "plan_node_count": len(nodes),
            "in_range_node_count": in_range,
            "out_of_range_node_count": out_of_range,
            "fully_covered": out_of_range == 0,
        },
        "event_coverage": by_event,
        "nodes": nodes,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True)
    parser.add_argument("--calibration", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    try:
        plan = load_json(args.plan)
        calibration = load_json(args.calibration)
        report = calibration_coverage(plan, calibration)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        parser.error(str(exc))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "output": str(output),
        "plan_id": report["plan_id"],
        **report["summary"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
