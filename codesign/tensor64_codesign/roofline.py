"""Timing-free resource rooflines derived from canonical Tensor64 Chakra plans.

This module deliberately computes work/capacity/dependency floors before timing.
A Chakra plan may represent one semantic operation rather than one model token,
so token-normalized totals are emitted only when the caller supplies an explicit
integer invocations-per-token multiplier.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict, deque
from pathlib import Path
from typing import Any

from .chakra_plan import ChakraPlanError, validate_chakra_plan
from .ids import stable_id
from .manifests import load_json


ROOFLINE_KIND = "tensor64_candidate_resource_roofline"
ROOFLINE_SCHEMA_VERSION = 1


class RooflineError(ValueError):
    """Raised when a plan cannot support honest resource-floor accounting."""


def _nonnegative_int(value: Any, field: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise RooflineError(f"{field} must be a non-negative integer")
    return value


def _positive_int(value: Any, field: str) -> int:
    value = _nonnegative_int(value, field)
    if value == 0:
        raise RooflineError(f"{field} must be positive")
    return value


def _node_work(node: dict[str, Any]) -> dict[str, int]:
    attrs = node["attributes"]
    work: dict[str, int] = {}
    for name in ("bytes", "bytes_read", "bytes_written", "mac_count"):
        key = f"tensor64.{name}"
        if key in attrs:
            work[name] = _nonnegative_int(attrs[key], f"{node['plan_node_id']} {key}")
    return work


def _dependency_metrics(plan: dict[str, Any]) -> dict[str, int]:
    nodes = plan["nodes"]
    by_id = {node["plan_node_id"]: node for node in nodes}
    predecessors: dict[str, list[str]] = {}
    children: dict[str, list[str]] = defaultdict(list)
    indegree: dict[str, int] = {}
    data_edges = 0
    control_edges = 0
    cross_resource_edges = 0

    for node in nodes:
        node_id = node["plan_node_id"]
        dependencies = [*node["data_deps"], *node["ctrl_deps"]]
        predecessors[node_id] = dependencies
        indegree[node_id] = len(dependencies)
        data_edges += len(node["data_deps"])
        control_edges += len(node["ctrl_deps"])
        for dependency in dependencies:
            children[dependency].append(node_id)
            if by_id[dependency]["resource_id"] != node["resource_id"]:
                cross_resource_edges += 1

    order_key = {
        node["plan_node_id"]: node["chakra_node_id"]
        for node in nodes
    }
    ready = deque(sorted(
        (node_id for node_id, degree in indegree.items() if degree == 0),
        key=order_key.__getitem__,
    ))
    depths: dict[str, int] = {}
    cross_resource_depths: dict[str, int] = {}
    visited = 0

    while ready:
        node_id = ready.popleft()
        visited += 1
        node = by_id[node_id]
        dependencies = predecessors[node_id]
        depths[node_id] = 1 + max(
            (depths[dependency] for dependency in dependencies), default=0
        )
        cross_resource_depths[node_id] = max(
            (
                cross_resource_depths[dependency]
                + int(by_id[dependency]["resource_id"] != node["resource_id"])
                for dependency in dependencies
            ),
            default=0,
        )
        newly_ready: list[str] = []
        for child in children[node_id]:
            indegree[child] -= 1
            if indegree[child] == 0:
                newly_ready.append(child)
        for child in sorted(newly_ready, key=order_key.__getitem__):
            ready.append(child)

    if visited != len(nodes):
        raise RooflineError("validated Chakra plan unexpectedly contains a dependency cycle")

    terminal = plan["terminal_node_id"]
    return {
        "data_dependency_edges": data_edges,
        "control_dependency_edges": control_edges,
        "dependency_edges_total": data_edges + control_edges,
        "cross_resource_dependency_edges": cross_resource_edges,
        "terminal_dependency_chain_nodes": depths[terminal],
        "terminal_cross_resource_transitions": cross_resource_depths[terminal],
        "maximum_dependency_chain_nodes": max(depths.values()),
        "maximum_cross_resource_transitions": max(cross_resource_depths.values()),
    }

def _resource_work(plan: dict[str, Any]) -> tuple[
    dict[str, dict[str, int]],
    dict[str, dict[str, dict[str, int]]],
]:
    resource_totals: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    event_totals: dict[str, dict[str, dict[str, int]]] = defaultdict(
        lambda: defaultdict(lambda: defaultdict(int))
    )
    for node in plan["nodes"]:
        resource = node["resource_id"]
        event = node["event_kind"]
        work = _node_work(node)
        resource_totals[resource]["event_count"] += 1
        event_totals[resource][event]["event_count"] += 1
        for field, value in work.items():
            resource_totals[resource][field] += value
            event_totals[resource][event][field] += value
    return (
        {
            resource: dict(sorted(values.items()))
            for resource, values in sorted(resource_totals.items())
        },
        {
            resource: {
                event: dict(sorted(values.items()))
                for event, values in sorted(events.items())
            }
            for resource, events in sorted(event_totals.items())
        },
    )


def _exact_work_vector(
    plan: dict[str, Any],
    resource_totals: dict[str, dict[str, int]],
) -> dict[str, Any]:
    accounting = plan["accounting"]
    pi_bytes = _nonnegative_int(accounting["pi_slab_bytes"], "pi_slab_bytes")
    sp_weight = _nonnegative_int(accounting["sp_dma_weight_bytes"], "sp_dma_weight_bytes")
    sp_activation = _nonnegative_int(
        accounting["sp_dma_activation_bytes"], "sp_dma_activation_bytes"
    )
    sp_output = _nonnegative_int(
        accounting["sp_dma_group_dot_bytes"], "sp_dma_group_dot_bytes"
    )
    rsp_macs = _nonnegative_int(accounting["rsp_mac_count"], "rsp_mac_count")

    if resource_totals.get("pi_dma", {}).get("bytes", 0) != pi_bytes:
        raise RooflineError("PI event ledger disagrees with plan accounting")
    expected_sp = sp_weight + sp_activation + sp_output
    if resource_totals.get("sp_dma", {}).get("bytes", 0) != expected_sp:
        raise RooflineError("SP DMA event ledger disagrees with plan accounting")
    if resource_totals.get("rsp", {}).get("mac_count", 0) != rsp_macs:
        raise RooflineError("RSP MAC event ledger disagrees with plan accounting")

    cpu = resource_totals.get("cpu", {})
    return {
        "cartridge_pi_bytes": pi_bytes,
        "sp_dma_bytes": {
            "total": expected_sp,
            "weight_to_dmem": sp_weight,
            "activation_to_dmem": sp_activation,
            "group_dot_to_rdram": sp_output,
        },
        "rsp_mac_count": rsp_macs,
        "rsp_command_count": _nonnegative_int(
            accounting["rsp_command_count"], "rsp_command_count"
        ),
        "rsp_resident_chunk_count": _nonnegative_int(
            accounting["rsp_resident_chunk_count"], "rsp_resident_chunk_count"
        ),
        "cpu_explicit_bytes": {
            "read": cpu.get("bytes_read", 0),
            "written": cpu.get("bytes_written", 0),
            "transfer_or_invalidate": cpu.get("bytes", 0),
        },
    }


def _capacity_vector(plan: dict[str, Any]) -> dict[str, Any]:
    resources = plan["resources"]
    try:
        rdram = resources["rdram"]
        dmem = resources["rsp_dmem"]
        rdram_capacity = _positive_int(rdram["capacity_bytes"], "RDRAM capacity")
        rdram_working = _nonnegative_int(
            rdram["projection_working_set_bytes"], "RDRAM working set"
        )
        dmem_capacity = _positive_int(dmem["capacity_bytes"], "RSP DMEM capacity")
        dmem_allocation = _nonnegative_int(
            dmem["kernel_allocation_bytes"], "RSP DMEM allocation"
        )
    except KeyError as exc:
        raise RooflineError("plan resource capacity ledger is incomplete") from exc
    if rdram_working > rdram_capacity or dmem_allocation > dmem_capacity:
        raise RooflineError("plan exceeds a declared memory capacity")
    return {
        "rdram": {
            "capacity_bytes": rdram_capacity,
            "working_set_bytes": rdram_working,
            "slack_bytes": rdram_capacity - rdram_working,
        },
        "rsp_dmem": {
            "capacity_bytes": dmem_capacity,
            "allocation_bytes": dmem_allocation,
            "slack_bytes": dmem_capacity - dmem_allocation,
        },
        "persistent_model_state": {
            "status": "not_modeled_at_semantic_op_plan_scope",
            "bytes": None,
        },
        "transient_model_peak": {
            "status": "projection_working_set_only_not_whole_model_liveness",
            "bytes": rdram_working,
        },
    }


def _multiply_value(value: Any, multiplier: int) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value * multiplier
    if isinstance(value, dict):
        return {key: _multiply_value(item, multiplier) for key, item in value.items()}
    return value


def build_candidate_roofline(
    plan: dict[str, Any],
    *,
    invocations_per_token: int | None = None,
) -> dict[str, Any]:
    """Build exact timing-free work/capacity/dependency accounting for one plan."""
    try:
        validate_chakra_plan(plan)
    except ChakraPlanError as exc:
        raise RooflineError(f"invalid Chakra plan: {exc}") from exc

    if invocations_per_token is not None:
        invocations_per_token = _positive_int(
            invocations_per_token, "invocations_per_token"
        )

    lineage = plan["lineage"]
    resource_totals, event_totals = _resource_work(plan)
    exact_work = _exact_work_vector(plan, resource_totals)
    dependencies = _dependency_metrics(plan)
    capacities = _capacity_vector(plan)

    token_normalized: dict[str, Any]
    if invocations_per_token is None:
        token_normalized = {
            "status": "not_available_without_explicit_model_level_invocations_per_token",
            "invocations_per_token": None,
            "exact_work": None,
        }
    else:
        token_normalized = {
            "status": "explicit_invocation_multiplier_applied",
            "invocations_per_token": invocations_per_token,
            "exact_work": _multiply_value(exact_work, invocations_per_token),
        }

    return {
        "artifact_kind": ROOFLINE_KIND,
        "schema_version": ROOFLINE_SCHEMA_VERSION,
        "roofline_id": stable_id(
            "roofline",
            plan["plan_id"],
            invocations_per_token,
            ROOFLINE_SCHEMA_VERSION,
        ),
        "plan_id": plan["plan_id"],
        "lineage": {
            key: lineage[key]
            for key in (
                "model_revision_id",
                "semantic_op_id",
                "layout_id",
                "candidate_id",
                "mapping_id",
                "kernel_id",
                "hardware_profile_id",
                "calibration_revision",
            )
        },
        "scope": {
            "kind": "one_canonical_chakra_plan_execution",
            "operator": plan["workload"]["operator"],
            "timing_included": False,
            "physical_service_rates_included": False,
            "token_normalization": token_normalized["status"],
        },
        "exact_work": exact_work,
        "resource_work": resource_totals,
        "event_work": event_totals,
        "capacity": capacities,
        "synchronization": dependencies,
        "token_normalized": token_normalized,
        "lower_bound_status": {
            "work_vector": "complete_for_plan_scope",
            "latency_floor": "not_computed_without_independent_physical_service_rates",
            "simulator_prediction_used": False,
            "ares_timing_used": False,
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, help="canonical Tensor64 Chakra plan JSON")
    parser.add_argument("--output", required=True, help="resource roofline JSON output")
    parser.add_argument(
        "--invocations-per-token",
        type=int,
        default=None,
        help=(
            "explicit model-level number of executions of this exact plan per token; "
            "omit rather than guessing"
        ),
    )
    args = parser.parse_args(argv)
    roofline = build_candidate_roofline(
        load_json(args.plan),
        invocations_per_token=args.invocations_per_token,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(roofline, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "roofline_id": roofline["roofline_id"],
                "candidate_id": roofline["lineage"]["candidate_id"],
                "scope": roofline["scope"]["kind"],
                "cartridge_pi_bytes": roofline["exact_work"]["cartridge_pi_bytes"],
                "rsp_mac_count": roofline["exact_work"]["rsp_mac_count"],
                "output": str(output),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
