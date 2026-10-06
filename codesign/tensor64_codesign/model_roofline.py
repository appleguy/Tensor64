"""Aggregate semantic-op rooflines into a timing-free whole-model resource vector."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from .ids import stable_id
from .manifests import load_json
from .model_candidate import (
    MODEL_CANDIDATE_KIND,
    validate_model_candidate_manifest,
)
from .roofline import ROOFLINE_KIND, ROOFLINE_SCHEMA_VERSION


MODEL_ROOFLINE_KIND = "tensor64_model_resource_roofline"
MODEL_ROOFLINE_SCHEMA_VERSION = 1


class ModelRooflineError(ValueError):
    """Raised when model-level resource aggregation is not reproducible."""


def _nonnegative_int(value: Any, field: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ModelRooflineError(f"{field} must be a non-negative integer")
    return value


def _stable(value: Any, kind: str, field: str) -> str:
    if (
        not isinstance(value, str)
        or not value.startswith(f"t64:{kind}:v1:")
        or len(value) != len(f"t64:{kind}:v1:") + 24
    ):
        raise ModelRooflineError(f"{field} must be a stable {kind} ID")
    try:
        int(value.rsplit(":", 1)[1], 16)
    except ValueError as exc:
        raise ModelRooflineError(f"{field} must be a stable {kind} ID") from exc
    return value


def _validate_plan_roofline(roofline: dict[str, Any]) -> None:
    if roofline.get("artifact_kind") != ROOFLINE_KIND:
        raise ModelRooflineError("input is not a Tensor64 per-plan resource roofline")
    if roofline.get("schema_version") != ROOFLINE_SCHEMA_VERSION:
        raise ModelRooflineError("unsupported per-plan roofline schema version")
    _stable(roofline.get("roofline_id"), "roofline", "roofline_id")
    _stable(roofline.get("plan_id"), "plan", "plan_id")

    lineage = roofline.get("lineage")
    if not isinstance(lineage, dict):
        raise ModelRooflineError("per-plan roofline lineage is missing")
    for kind, field in (
        ("model_revision", "model_revision_id"),
        ("semantic_op", "semantic_op_id"),
        ("hardware_profile", "hardware_profile_id"),
        ("calibration_revision", "calibration_revision"),
    ):
        _stable(lineage.get(field), kind, f"lineage.{field}")

    exact = roofline.get("exact_work")
    if not isinstance(exact, dict):
        raise ModelRooflineError("per-plan roofline exact_work is missing")
    _nonnegative_int(exact.get("cartridge_pi_bytes"), "exact_work.cartridge_pi_bytes")
    sp = exact.get("sp_dma_bytes")
    if not isinstance(sp, dict):
        raise ModelRooflineError("exact_work.sp_dma_bytes is missing")
    sp_parts = [
        _nonnegative_int(sp.get(name), f"exact_work.sp_dma_bytes.{name}")
        for name in ("weight_to_dmem", "activation_to_dmem", "group_dot_to_rdram")
    ]
    sp_total = _nonnegative_int(sp.get("total"), "exact_work.sp_dma_bytes.total")
    if sum(sp_parts) != sp_total:
        raise ModelRooflineError("per-plan SP-DMA directional bytes do not sum to total")
    for name in ("rsp_mac_count", "rsp_command_count", "rsp_resident_chunk_count"):
        _nonnegative_int(exact.get(name), f"exact_work.{name}")
    cpu = exact.get("cpu_explicit_bytes")
    if not isinstance(cpu, dict):
        raise ModelRooflineError("exact_work.cpu_explicit_bytes is missing")
    for name in ("read", "written", "transfer_or_invalidate"):
        _nonnegative_int(cpu.get(name), f"exact_work.cpu_explicit_bytes.{name}")

    sync = roofline.get("synchronization")
    if not isinstance(sync, dict):
        raise ModelRooflineError("per-plan synchronization accounting is missing")
    for name in (
        "data_dependency_edges",
        "control_dependency_edges",
        "dependency_edges_total",
        "cross_resource_dependency_edges",
        "terminal_dependency_chain_nodes",
        "terminal_cross_resource_transitions",
        "maximum_dependency_chain_nodes",
        "maximum_cross_resource_transitions",
    ):
        _nonnegative_int(sync.get(name), f"synchronization.{name}")

    capacity = roofline.get("capacity")
    if not isinstance(capacity, dict):
        raise ModelRooflineError("per-plan capacity accounting is missing")
    for area, field in (
        ("rdram", "working_set_bytes"),
        ("rsp_dmem", "allocation_bytes"),
    ):
        section = capacity.get(area)
        if not isinstance(section, dict):
            raise ModelRooflineError(f"capacity.{area} is missing")
        _nonnegative_int(section.get(field), f"capacity.{area}.{field}")


def _index_rooflines(
    rooflines: list[dict[str, Any]],
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    by_id: dict[str, dict[str, Any]] = {}
    by_plan: dict[str, dict[str, Any]] = {}
    for roofline in rooflines:
        _validate_plan_roofline(roofline)
        roofline_id = roofline["roofline_id"]
        plan_id = roofline["plan_id"]
        if roofline_id in by_id:
            raise ModelRooflineError(f"duplicate roofline_id {roofline_id}")
        if plan_id in by_plan:
            raise ModelRooflineError(
                f"multiple supplied rooflines describe plan_id {plan_id}"
            )
        by_id[roofline_id] = roofline
        by_plan[plan_id] = roofline
    return by_id, by_plan


def _add_scaled(target: dict[str, int], source: dict[str, int], scale: int) -> None:
    for key, value in source.items():
        target[key] += _nonnegative_int(value, key) * scale


def build_model_resource_roofline(
    manifest: dict[str, Any],
    rooflines: list[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate mapped semantic operations and preserve unmapped gaps explicitly."""
    try:
        validate_model_candidate_manifest(manifest)
    except ValueError as exc:
        raise ModelRooflineError(f"invalid model candidate manifest: {exc}") from exc
    if manifest.get("artifact_kind") != MODEL_CANDIDATE_KIND:
        raise ModelRooflineError("unsupported model candidate manifest")

    by_id, _by_plan = _index_rooflines(rooflines)
    used_rooflines: set[str] = set()
    mapped_roles: list[str] = []
    missing_roles: list[str] = []
    operation_rows: list[dict[str, Any]] = []

    raw_pi = 0
    sp_totals: dict[str, int] = defaultdict(
        int,
        {
            "total": 0,
            "weight_to_dmem": 0,
            "activation_to_dmem": 0,
            "group_dot_to_rdram": 0,
        },
    )
    cpu_totals: dict[str, int] = defaultdict(
        int,
        {"read": 0, "written": 0, "transfer_or_invalidate": 0},
    )
    rsp_macs = 0
    rsp_commands = 0
    rsp_chunks = 0
    sync_totals: dict[str, int] = defaultdict(
        int,
        {
            "data_dependency_edges": 0,
            "control_dependency_edges": 0,
            "dependency_edges_total": 0,
            "cross_resource_dependency_edges": 0,
            "terminal_dependency_chain_nodes": 0,
            "terminal_cross_resource_transitions": 0,
        },
    )
    max_rdram_working = 0
    max_rsp_dmem = 0
    profile_pairs: set[tuple[str, str]] = set()

    for operation in manifest["operations"]:
        role = operation["role"]
        count = operation["invocations_per_token"]
        binding = operation["plan_binding"]
        if binding["status"] == "shape_only":
            missing_roles.append(role)
            operation_rows.append(
                {
                    "role": role,
                    "semantic_op_id": operation["semantic_op_id"],
                    "invocations_per_token": count,
                    "status": "shape_only_unmapped",
                    "plan_id": None,
                    "roofline_id": None,
                }
            )
            continue

        roofline_id = binding["roofline_id"]
        roofline = by_id.get(roofline_id)
        if roofline is None:
            raise ModelRooflineError(
                f"mapped operation {role!r} is missing roofline {roofline_id}"
            )
        if roofline["plan_id"] != binding["plan_id"]:
            raise ModelRooflineError(
                f"mapped operation {role!r} plan_id does not match supplied roofline"
            )
        lineage = roofline["lineage"]
        if lineage["semantic_op_id"] != operation["semantic_op_id"]:
            raise ModelRooflineError(
                f"mapped operation {role!r} semantic_op_id does not match roofline"
            )
        if lineage["model_revision_id"] != manifest["model_revision_id"]:
            raise ModelRooflineError(
                f"mapped operation {role!r} model_revision_id does not match manifest"
            )

        used_rooflines.add(roofline_id)
        mapped_roles.append(role)
        exact = roofline["exact_work"]
        raw_pi += exact["cartridge_pi_bytes"] * count
        _add_scaled(sp_totals, exact["sp_dma_bytes"], count)
        _add_scaled(cpu_totals, exact["cpu_explicit_bytes"], count)
        rsp_macs += exact["rsp_mac_count"] * count
        rsp_commands += exact["rsp_command_count"] * count
        rsp_chunks += exact["rsp_resident_chunk_count"] * count

        sync = roofline["synchronization"]
        for name in (
            "data_dependency_edges",
            "control_dependency_edges",
            "dependency_edges_total",
            "cross_resource_dependency_edges",
            "terminal_dependency_chain_nodes",
            "terminal_cross_resource_transitions",
        ):
            sync_totals[name] += sync[name] * count

        max_rdram_working = max(
            max_rdram_working,
            roofline["capacity"]["rdram"]["working_set_bytes"],
        )
        max_rsp_dmem = max(
            max_rsp_dmem,
            roofline["capacity"]["rsp_dmem"]["allocation_bytes"],
        )
        profile_pairs.add(
            (lineage["hardware_profile_id"], lineage["calibration_revision"])
        )
        operation_rows.append(
            {
                "role": role,
                "semantic_op_id": operation["semantic_op_id"],
                "invocations_per_token": count,
                "status": "mapped",
                "plan_id": binding["plan_id"],
                "roofline_id": roofline_id,
                "per_invocation_exact_work": exact,
            }
        )

    unused = sorted(set(by_id) - used_rooflines)
    if unused:
        raise ModelRooflineError(
            "supplied rooflines are not referenced by the manifest: " + ", ".join(unused)
        )
    if len(profile_pairs) > 1:
        raise ModelRooflineError(
            "mapped operations mix hardware profiles or calibration revisions"
        )

    coverage_status = "complete" if not missing_roles else "partial"
    manifest_pi = manifest["derived_accounting"][
        "steady_state_cartridge_bytes_per_token"
    ]
    pi_difference = manifest_pi - raw_pi if coverage_status == "complete" else None

    hardware_binding: dict[str, Any]
    if profile_pairs:
        hardware_profile_id, calibration_revision = next(iter(profile_pairs))
        hardware_binding = {
            "status": "single_profile",
            "hardware_profile_id": hardware_profile_id,
            "calibration_revision": calibration_revision,
        }
    else:
        hardware_binding = {
            "status": "unmapped",
            "hardware_profile_id": None,
            "calibration_revision": None,
        }

    memory = manifest["derived_accounting"]
    source_ids = sorted(used_rooflines)
    artifact = {
        "artifact_kind": MODEL_ROOFLINE_KIND,
        "schema_version": MODEL_ROOFLINE_SCHEMA_VERSION,
        "roofline_id": stable_id(
            "roofline",
            "whole_model",
            manifest["candidate_id"],
            source_ids,
            MODEL_ROOFLINE_SCHEMA_VERSION,
        ),
        "model_candidate_id": manifest["candidate_id"],
        "model_id": manifest["model_id"],
        "model_revision_id": manifest["model_revision_id"],
        "coverage": {
            "status": coverage_status,
            "mapped_roles": sorted(mapped_roles),
            "shape_only_roles": sorted(missing_roles),
            "mapped_operation_count": len(mapped_roles),
            "total_operation_count": len(manifest["operations"]),
        },
        "hardware_binding": hardware_binding,
        "source_roofline_ids": source_ids,
        "operations": operation_rows,
        "resource_work_per_token": {
            "cartridge_pi_bytes": {
                "mapped_plan_reload_baseline": raw_pi,
                "manifest_residency_adjusted": manifest_pi,
                "manifest_minus_reload_baseline": pi_difference,
                "comparison_status": (
                    "complete_mapping"
                    if coverage_status == "complete"
                    else "partial_mapping_do_not_compare"
                ),
            },
            "sp_dma_bytes": dict(sorted(sp_totals.items())),
            "rsp_mac_count": rsp_macs,
            "rsp_command_count": rsp_commands,
            "rsp_resident_chunk_count": rsp_chunks,
            "cpu_explicit_bytes": dict(sorted(cpu_totals.items())),
        },
        "memory": {
            "unique_weight_bytes": memory["unique_weight_bytes"],
            "cartridge_resident_weight_bytes": memory["cartridge_resident_weight_bytes"],
            "rdram_pinned_weight_bytes": memory["rdram_pinned_weight_bytes"],
            "rdram_reusable_weight_bytes": memory["rdram_reusable_weight_bytes"],
            "persistent_state_fixed_bytes": memory["persistent_state_fixed_bytes"],
            "persistent_state_max_context_bytes": memory[
                "persistent_state_max_context_bytes"
            ],
            "manifest_transient_peak_bytes": memory["transient_peak_bytes"],
            "manifest_reserved_rdram_bytes": memory["reserved_rdram_bytes"],
            "manifest_max_context_resident_plus_transient_bytes": memory[
                "max_context_resident_plus_transient_bytes"
            ],
            "max_mapped_plan_rdram_working_set_bytes": max_rdram_working,
            "max_mapped_plan_rsp_dmem_allocation_bytes": max_rsp_dmem,
        },
        "synchronization_per_token": {
            "status": (
                "sum_of_repeated_plan_structure_not_global_schedule_depth"
            ),
            **dict(sorted(sync_totals.items())),
        },
        "lower_bound_status": {
            "resource_vector": (
                "complete_for_manifest"
                if coverage_status == "complete"
                else "partial_unmapped_operations"
            ),
            "latency_floor": "not_computed_without_independent_physical_service_rates",
            "simulator_prediction_used": False,
            "ares_timing_used": False,
        },
    }
    return artifact


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="whole-model candidate manifest")
    parser.add_argument(
        "--roofline",
        action="append",
        default=[],
        help="per-plan roofline JSON; repeat for every mapped operation",
    )
    parser.add_argument("--output", required=True, help="whole-model roofline output JSON")
    args = parser.parse_args(argv)

    artifact = build_model_resource_roofline(
        load_json(args.manifest),
        [load_json(path) for path in args.roofline],
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(artifact, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "roofline_id": artifact["roofline_id"],
                "model_candidate_id": artifact["model_candidate_id"],
                "coverage": artifact["coverage"]["status"],
                "cartridge_bytes_per_token": artifact["resource_work_per_token"][
                    "cartridge_pi_bytes"
                ]["manifest_residency_adjusted"],
                "rsp_mac_count": artifact["resource_work_per_token"]["rsp_mac_count"],
                "output": str(output),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
