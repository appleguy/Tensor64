"""Generate deterministic standalone hardware-probe specifications from model candidates."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .ids import stable_id
from .manifests import load_json
from .model_candidate import validate_model_candidate_manifest


SYNTHETIC_PROBE_KIND = "tensor64_synthetic_probe_plan"
SYNTHETIC_PROBE_SCHEMA_VERSION = 1


class SyntheticProbeError(ValueError):
    """Raised when a model candidate cannot produce an honest probe specification."""


def _matrix_macs_per_invocation(operation: dict[str, Any]) -> int | None:
    role = operation["role"]
    shape = operation["shape"]
    if "matrix_elements" in shape:
        return shape["matrix_elements"]
    matrix_role = (
        "projection" in role
        or "expert" in role
        or role == "router_scores"
    )
    if matrix_role and "rows" in shape and "columns" in shape:
        return shape["rows"] * shape["columns"]
    return None


def _resource_hypothesis(role: str) -> str:
    if role == "router_scores":
        return "cpu_integer_candidate"
    if "embedding" in role:
        return "pi_dma_plus_cpu_lookup_candidate"
    if "projection" in role or "expert" in role:
        return "rsp_vector_candidate"
    if "state" in role or "recurrent" in role:
        return "rsp_vector_or_cpu_candidate"
    if "attention_context" in role:
        return "mixed_rsp_cpu_candidate"
    return "unresolved"


def build_synthetic_probe_plan(manifest: dict[str, Any]) -> dict[str, Any]:
    try:
        validate_model_candidate_manifest(manifest)
    except ValueError as exc:
        raise SyntheticProbeError(f"invalid model candidate manifest: {exc}") from exc

    references: dict[str, list[str]] = defaultdict(list)
    invocation_references: Counter[str] = Counter()
    for operation in manifest["operations"]:
        for weight_id in operation["weight_set_ids"]:
            references[weight_id].append(operation["role"])
            invocation_references[weight_id] += operation["invocations_per_token"]

    movement_cases: list[dict[str, Any]] = []
    steady_cartridge_bytes = 0
    sequence_cartridge_bytes = 0
    for weight in manifest["weight_sets"]:
        weight_id = weight["weight_set_id"]
        referenced_roles = sorted(references[weight_id])
        bytes_per_load = weight["cartridge_bytes_per_load"]
        policy = weight["load_policy"]
        if policy == "per_invocation":
            steady_loads = invocation_references[weight_id]
            sequence_loads = 0
        elif policy == "per_token":
            steady_loads = 1 if referenced_roles else 0
            sequence_loads = 0
        else:
            steady_loads = 0
            sequence_loads = 1 if referenced_roles else 0
        steady_bytes = steady_loads * bytes_per_load
        sequence_bytes = sequence_loads * bytes_per_load
        steady_cartridge_bytes += steady_bytes
        sequence_cartridge_bytes += sequence_bytes
        movement_cases.append(
            {
                "probe_case_id": stable_id(
                    "probe_case", manifest["candidate_id"], "weight", weight_id
                ),
                "case_kind": "weight_movement",
                "weight_set_id": weight_id,
                "referenced_roles": referenced_roles,
                "load_policy": policy,
                "total_unique_bytes": weight["total_bytes"],
                "runtime_residency": weight["runtime_residency"],
                "cartridge_bytes_per_load": bytes_per_load,
                "steady_state_loads_per_token": steady_loads,
                "steady_state_cartridge_bytes_per_token": steady_bytes,
                "sequence_loads": sequence_loads,
                "sequence_load_cartridge_bytes": sequence_bytes,
                "timed_boundary": (
                    "pi_issue_to_observed_completion"
                    if bytes_per_load
                    else "no_cartridge_transfer"
                ),
                "synchronization": {
                    "before_sample": "drained",
                    "after_sample": "drained",
                    "cross_case_overlap": "disabled_for_isolation",
                },
            }
        )

    if (
        steady_cartridge_bytes
        != manifest["derived_accounting"]["steady_state_cartridge_bytes_per_token"]
    ):
        raise SyntheticProbeError(
            "movement cases do not reproduce manifest steady-state cartridge bytes"
        )
    if (
        sequence_cartridge_bytes
        != manifest["derived_accounting"]["sequence_load_cartridge_bytes"]
    ):
        raise SyntheticProbeError(
            "movement cases do not reproduce manifest sequence-load cartridge bytes"
        )

    compute_cases: list[dict[str, Any]] = []
    matrix_macs_per_token = 0
    for operation in manifest["operations"]:
        macs = _matrix_macs_per_invocation(operation)
        if macs is not None:
            matrix_macs_per_token += macs * operation["invocations_per_token"]
        compute_cases.append(
            {
                "probe_case_id": stable_id(
                    "probe_case",
                    manifest["candidate_id"],
                    "compute",
                    operation["role"],
                ),
                "case_kind": "operation_shape",
                "role": operation["role"],
                "semantic_op_id": operation["semantic_op_id"],
                "shape": operation["shape"],
                "invocations_per_token": operation["invocations_per_token"],
                "weight_set_ids": operation["weight_set_ids"],
                "matrix_macs_per_invocation": macs,
                "matrix_macs_per_token": (
                    None if macs is None else macs * operation["invocations_per_token"]
                ),
                "resource_hypothesis": _resource_hypothesis(operation["role"]),
                "plan_binding_status": operation["plan_binding"]["status"],
                "timed_boundary": (
                    "compute_only_after_inputs_and_weights_staged"
                    if macs is not None
                    else "operation_specific_boundary_unresolved"
                ),
                "synchronization": {
                    "before_sample": (
                        "inputs_and_required_weights_staged"
                        if macs is not None
                        else "case_specific"
                    ),
                    "after_sample": (
                        "compute_completion_drained"
                        if macs is not None
                        else "case_specific"
                    ),
                    "cross_case_overlap": "disabled_for_isolation",
                },
            }
        )

    state_cases = []
    for state in manifest["memory"]["state_tensors"]:
        max_bytes = (
            state["fixed_bytes"]
            + state["bytes_per_position"] * state["max_positions"]
        )
        state_cases.append(
            {
                "probe_case_id": stable_id(
                    "probe_case",
                    manifest["candidate_id"],
                    "state",
                    state["name"],
                ),
                "case_kind": "state_capacity",
                "name": state["name"],
                "state_kind": state["kind"],
                "fixed_bytes": state["fixed_bytes"],
                "bytes_per_position": state["bytes_per_position"],
                "max_positions": state["max_positions"],
                "bytes_at_max_context": max_bytes,
                "timed_boundary": "state_access_pattern_unresolved",
                "synchronization": {
                    "before_sample": "state_initialized",
                    "after_sample": "state_update_drained",
                    "cross_case_overlap": "disabled_for_isolation",
                },
            }
        )

    expected_active = manifest["training"]["active_parameter_count_per_token"]
    matrix_cross_check = {
        "derived_matrix_macs_per_token": matrix_macs_per_token,
        "manifest_active_parameter_count_per_token": expected_active,
        "status": (
            "matches_manifest_active_parameter_count"
            if matrix_macs_per_token == expected_active
            else "not_equivalent_or_incomplete"
        ),
    }

    return {
        "artifact_kind": SYNTHETIC_PROBE_KIND,
        "schema_version": SYNTHETIC_PROBE_SCHEMA_VERSION,
        "probe_plan_id": stable_id(
            "probe_plan",
            manifest["candidate_id"],
            SYNTHETIC_PROBE_SCHEMA_VERSION,
        ),
        "model_candidate_id": manifest["candidate_id"],
        "model_revision_id": manifest["model_revision_id"],
        "scope": {
            "status": "software_probe_spec_only",
            "physical_execution": "not_performed",
            "global_schedule": "not_encoded_standalone_cases_only",
            "timing_claims": False,
            "cross_case_overlap_assumed": False,
        },
        "expected_accounting": {
            "steady_state_cartridge_bytes_per_token": steady_cartridge_bytes,
            "sequence_load_cartridge_bytes": sequence_cartridge_bytes,
            "matrix_cross_check": matrix_cross_check,
            "persistent_state_max_context_bytes": manifest["derived_accounting"][
                "persistent_state_max_context_bytes"
            ],
        },
        "weight_movement_cases": movement_cases,
        "operation_shape_cases": compute_cases,
        "state_capacity_cases": state_cases,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    plan = build_synthetic_probe_plan(load_json(args.manifest))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "probe_plan_id": plan["probe_plan_id"],
                "model_candidate_id": plan["model_candidate_id"],
                "weight_case_count": len(plan["weight_movement_cases"]),
                "operation_case_count": len(plan["operation_shape_cases"]),
                "state_case_count": len(plan["state_capacity_cases"]),
                "output": str(output),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
