"""Pre-observation held-out composed-case definitions for Tensor64 U11.

This module freezes *which execution schedules* will be evaluated and *how* they
will be scored without freezing stale calibration or prediction values. Final
plan/profile/calibration/prediction bindings are intentionally deferred until
U09/U10 complete.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

from .chakra_plan import validate_chakra_plan
from .ids import stable_id
from .manifests import load_json


CASE_SET_KIND = "tensor64_heldout_composed_case_set"
CASE_SET_SCHEMA_VERSION = 1
EXPECTED_CASE_COUNT = 5

_LINEAGE_ATTRIBUTE_KEYS = frozenset(
    {
        "tensor64.artifact_kind",
        "tensor64.candidate_id",
        "tensor64.mapping_id",
        "tensor64.model_revision_id",
        "tensor64.semantic_op_id",
        "tensor64.layout_id",
        "tensor64.kernel_id",
        "tensor64.hardware_profile_id",
        "tensor64.calibration_revision",
        "tensor64.plan_id",
        "tensor64.plan_node_id",
        "tensor64.timing_status",
    }
)


class HeldoutCaseError(ValueError):
    """Raised when a proposed U11 held-out case set is not preregisterable."""


def _canonical_sha256(value: Any) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _schedule_structure(plan: dict[str, Any]) -> dict[str, Any]:
    node_id_to_key = {
        node["plan_node_id"]: node["logical_key"] for node in plan["nodes"]
    }
    if len(node_id_to_key) != len(plan["nodes"]):
        raise HeldoutCaseError("plan contains duplicate plan_node_id values")

    nodes: list[dict[str, Any]] = []
    for node in plan["nodes"]:
        attrs = {
            key: value
            for key, value in sorted(node.get("attributes", {}).items())
            if key not in _LINEAGE_ATTRIBUTE_KEYS
        }
        try:
            data_deps = [node_id_to_key[item] for item in node.get("data_deps", [])]
            ctrl_deps = [node_id_to_key[item] for item in node.get("ctrl_deps", [])]
        except KeyError as exc:
            raise HeldoutCaseError(
                f"plan node {node['logical_key']} references unknown dependency {exc}"
            ) from exc
        nodes.append(
            {
                "logical_key": node["logical_key"],
                "type": node["type"],
                "event_kind": node["event_kind"],
                "resource_id": node["resource_id"],
                "data_deps": data_deps,
                "ctrl_deps": ctrl_deps,
                "work_attributes": attrs,
            }
        )

    terminal_node_id = plan.get("terminal_node_id")
    if terminal_node_id not in node_id_to_key:
        raise HeldoutCaseError("plan terminal_node_id is absent from plan nodes")

    return {
        "terminal_logical_key": node_id_to_key[terminal_node_id],
        "nodes": nodes,
    }


def _build_case(plan: dict[str, Any]) -> dict[str, Any]:
    try:
        validate_chakra_plan(plan)
    except ValueError as exc:
        raise HeldoutCaseError(str(exc)) from exc

    lineage = plan["lineage"]
    required_identity = (
        "mapping_id",
        "model_revision_id",
        "semantic_op_id",
        "layout_id",
        "kernel_id",
    )
    for field in required_identity:
        if not isinstance(lineage.get(field), str) or not lineage[field]:
            raise HeldoutCaseError(f"plan lineage is missing {field}")

    structure = _schedule_structure(plan)
    structure_sha256 = _canonical_sha256(structure)
    identity = {
        field: lineage[field] for field in required_identity
    }
    identity["schedule_structure_sha256"] = structure_sha256
    case_id = stable_id("heldout_case", identity)

    event_counts = Counter(node["event_kind"] for node in plan["nodes"])
    resource_counts = Counter(node["resource_id"] for node in plan["nodes"])

    return {
        "case_id": case_id,
        "case_identity": identity,
        "preparation_source": {
            "candidate_id": lineage["candidate_id"],
            "plan_id": plan["plan_id"],
            "note": (
                "Source plan used only to preregister schedule structure. "
                "Final U10/P6 lineage must rebind without changing structure."
            ),
        },
        "schedule_structure": {
            "sha256": structure_sha256,
            "node_count": len(plan["nodes"]),
            "terminal_logical_key": structure["terminal_logical_key"],
            "logical_key_sequence_sha256": _canonical_sha256(
                [node["logical_key"] for node in structure["nodes"]]
            ),
            "event_kind_counts": dict(sorted(event_counts.items())),
            "resource_node_counts": dict(sorted(resource_counts.items())),
        },
        "correlation_contract": {
            "all_plan_nodes_required": True,
            "terminal_node_must_end_schedule": True,
            "dependencies_must_be_observed_in_order": True,
            "required_stable_identifiers": [
                "run_id",
                "plan_node_id",
                "candidate_id",
                "mapping_id",
                "model_revision_id",
                "semantic_op_id",
                "layout_id",
                "kernel_id",
                "hardware_profile_id",
                "calibration_revision",
            ],
            "required_interval_measurements": [
                "trace_start_ticks",
                "trace_end_ticks",
                "trace_uncertainty_ticks",
            ],
            "capture_requirements": {
                "source_kind": "physical",
                "capture_state": "complete",
                "fit_run_id_disjointness_required": True,
            },
        },
        "deferred_final_bindings": {
            "stage": "P6/U11-FINAL after U09/U10",
            "fields": [
                "candidate_id",
                "plan_id",
                "hardware_profile_id",
                "calibration_revision",
                "prediction_id",
                "heldout_freeze_id",
            ],
            "require_schedule_structure_sha256_match": True,
        },
    }


def match_plan_to_heldout_case(
    case_set: dict[str, Any],
    plan: dict[str, Any],
) -> dict[str, Any]:
    """Return the preregistered case matching a final plan, or fail closed."""
    if case_set.get("artifact_kind") != CASE_SET_KIND:
        raise HeldoutCaseError("held-out case set has the wrong artifact_kind")
    if case_set.get("schema_version") != CASE_SET_SCHEMA_VERSION:
        raise HeldoutCaseError("held-out case set has an unsupported schema_version")
    cases = case_set.get("cases")
    if not isinstance(cases, list) or not cases:
        raise HeldoutCaseError("held-out case set contains no cases")
    if case_set.get("case_count") != len(cases):
        raise HeldoutCaseError("held-out case set case_count disagrees with cases")

    expected_case_set_id = stable_id(
        "heldout_case_set",
        sorted(case.get("case_id") for case in cases),
        case_set.get("acceptance_metrics"),
        CASE_SET_SCHEMA_VERSION,
    )
    if case_set.get("case_set_id") != expected_case_set_id:
        raise HeldoutCaseError("held-out case set identity does not reproduce")

    derived = _build_case(plan)
    matches = [case for case in cases if case.get("case_id") == derived["case_id"]]
    if len(matches) != 1:
        raise HeldoutCaseError(
            "final plan does not match exactly one preregistered held-out case"
        )
    matched = matches[0]
    if matched.get("case_identity") != derived["case_identity"]:
        raise HeldoutCaseError("preregistered held-out case identity changed")
    if matched.get("schedule_structure") != derived["schedule_structure"]:
        raise HeldoutCaseError("final plan schedule structure changed after preregistration")
    return matched


def build_heldout_case_set(
    plans: list[dict[str, Any]],
    *,
    expected_case_count: int = EXPECTED_CASE_COUNT,
) -> dict[str, Any]:
    """Build the timing-free U11 held-out case preregistration."""
    if len(plans) != expected_case_count:
        raise HeldoutCaseError(
            f"expected exactly {expected_case_count} held-out plans, got {len(plans)}"
        )

    cases = sorted((_build_case(plan) for plan in plans), key=lambda row: row["case_id"])
    case_ids = [row["case_id"] for row in cases]
    if len(set(case_ids)) != len(case_ids):
        raise HeldoutCaseError("held-out case identities are not unique")

    mapping_ids = [row["case_identity"]["mapping_id"] for row in cases]
    if len(set(mapping_ids)) != len(mapping_ids):
        raise HeldoutCaseError("held-out case mappings are not unique")

    acceptance = {
        "source": "docs/ML_CODESIGN_ARCHITECTURE_SYNTHESIS_AND_IMPLEMENTATION_PLAN_2026-10-05.md#gate-a-useful-co-design-predictor",
        "gate_a_useful_codesign_predictor": {
            "spearman_rank_correlation_minimum": 0.90,
            "pairwise_ordering_accuracy_minimum": 0.90,
            "pairwise_ordering_physical_separation_threshold_fraction": 0.03,
            "predicted_winner_regret_maximum_fraction": 0.05,
            "physical_best_required_in_predicted_top_k": 3,
            "wall_latency_median_absolute_percentage_error_maximum": 15.0,
            "wall_latency_p90_absolute_percentage_error_maximum": 25.0,
            "issued_pi_byte_prediction_must_be_exact": True,
        },
        "residual_reporting": {
            "wall_residual_observed_minus_prediction": True,
            "node_duration_residual_observed_minus_prediction": True,
            "node_start_residual_observed_minus_prediction": True,
            "prediction_interval_relation": True,
            "systematic_error_classification_required_before_model_complexity": True,
        },
    }

    case_set_id = stable_id(
        "heldout_case_set",
        case_ids,
        acceptance,
        CASE_SET_SCHEMA_VERSION,
    )
    return {
        "artifact_kind": CASE_SET_KIND,
        "schema_version": CASE_SET_SCHEMA_VERSION,
        "case_set_id": case_set_id,
        "status": "prepared_pre_u10_not_finally_frozen",
        "case_count": len(cases),
        "selection_contract": {
            "selected_before_final_u10_predictions": True,
            "contains_predicted_timing_values": False,
            "contains_physical_heldout_observations": False,
            "case_identity_excludes_hardware_profile_and_calibration_revision": True,
            "final_bindings_deferred_until_u10": True,
        },
        "acceptance_metrics": acceptance,
        "cases": cases,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plan",
        action="append",
        required=True,
        help="Chakra plan JSON to preregister; pass exactly five times",
    )
    parser.add_argument("--output", required=True, help="case-set JSON output")
    args = parser.parse_args(argv)

    artifact = build_heldout_case_set([load_json(path) for path in args.plan])
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(artifact, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "artifact_kind": artifact["artifact_kind"],
                "case_set_id": artifact["case_set_id"],
                "case_count": artifact["case_count"],
                "status": artifact["status"],
                "output": str(output),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
