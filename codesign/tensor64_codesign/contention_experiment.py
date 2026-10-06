"""Derive the minimal contention experiments that can affect Tensor64 candidates.

The planner is timing-free.  It inspects Chakra DAG reachability to find nodes
that are legally concurrent inside the same physical contention group, then
cross-references those opportunities with the scheduler's measured pair-policy
snapshot.  Unresolved pairs that cannot overlap in any supplied candidate are
not promoted to physical experiments.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from itertools import combinations, product
from pathlib import Path
from typing import Any

from .calibration import EVENT_FEATURES
from .chakra_plan import validate_chakra_plan
from .ids import stable_id
from .manifests import load_json


CONTENTION_EXPERIMENT_KIND = "tensor64_contention_experiment_plan"
CONTENTION_EXPERIMENT_SCHEMA_VERSION = 1

_RESOLVED_POLICIES = {"physical_serialize", "physical_concurrent_slowdown"}


class ContentionExperimentError(ValueError):
    """Raised when candidate plans or contention policy cannot be compared."""


def _pair_key(first: str, second: str) -> str:
    return "|".join(sorted((first, second)))


def _contention_group(node: dict[str, Any]) -> str | None:
    value = node.get("attributes", {}).get("tensor64.contention_group")
    return value if isinstance(value, str) and value else None


def _feature_value(node: dict[str, Any]) -> tuple[str | None, int | None]:
    event = node.get("event_kind")
    definition = EVENT_FEATURES.get(event)
    if definition is None:
        return None, None
    feature_kind = definition[0]
    attrs = node.get("attributes", {})
    if feature_kind == "bytes":
        value = attrs.get("tensor64.bytes")
    elif feature_kind == "bytes_rw":
        value = attrs.get("tensor64.bytes_read", 0) + attrs.get(
            "tensor64.bytes_written", 0
        )
    elif feature_kind == "macs":
        value = attrs.get("tensor64.mac_count")
    else:
        return feature_kind, None
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        return feature_kind, None
    return feature_kind, value


def _node_descriptor(node: dict[str, Any]) -> dict[str, Any]:
    attrs = node.get("attributes", {})
    feature_kind, feature_value = _feature_value(node)
    dimensions = {
        key[len("tensor64.") :]: value
        for key, value in attrs.items()
        if key
        in {
            "tensor64.rdram_mod_16",
            "tensor64.rsp_dmem_mod_16",
        }
    }
    return {
        "plan_node_id": node["plan_node_id"],
        "event_kind": node["event_kind"],
        "resource_id": node["resource_id"],
        "work_boundary": attrs.get("tensor64.work_boundary"),
        "feature_kind": feature_kind,
        "feature_value": feature_value,
        "transfer_dimensions": dict(sorted(dimensions.items())),
    }


def _ancestors(plan: dict[str, Any]) -> dict[str, set[str]]:
    by_id = {node["plan_node_id"]: node for node in plan["nodes"]}
    memo: dict[str, set[str]] = {}

    def visit(node_id: str, visiting: set[str]) -> set[str]:
        if node_id in memo:
            return memo[node_id]
        if node_id in visiting:
            raise ContentionExperimentError("candidate plan contains a dependency cycle")
        visiting = {*visiting, node_id}
        node = by_id[node_id]
        direct = set(node.get("data_deps", [])) | set(node.get("ctrl_deps", []))
        result = set(direct)
        for dependency in direct:
            if dependency not in by_id:
                raise ContentionExperimentError(
                    f"candidate plan references unknown dependency {dependency}"
                )
            result |= visit(dependency, visiting)
        memo[node_id] = result
        return result

    for node_id in by_id:
        visit(node_id, set())
    return memo


def _canonical_nodes(
    first: dict[str, Any], second: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    return (
        (first, second)
        if first["resource_id"] <= second["resource_id"]
        else (second, first)
    )


def _opportunities(plan: dict[str, Any]) -> list[dict[str, Any]]:
    ancestors = _ancestors(plan)
    rows: list[dict[str, Any]] = []
    nodes = plan["nodes"]
    for index, first in enumerate(nodes):
        first_group = _contention_group(first)
        if first_group is None:
            continue
        for second in nodes[index + 1 :]:
            if second["resource_id"] == first["resource_id"]:
                continue
            if _contention_group(second) != first_group:
                continue
            first_id = first["plan_node_id"]
            second_id = second["plan_node_id"]
            if (
                first_id in ancestors[second_id]
                or second_id in ancestors[first_id]
            ):
                continue
            left, right = _canonical_nodes(first, second)
            rows.append(
                {
                    "candidate_id": plan["lineage"]["candidate_id"],
                    "plan_id": plan["plan_id"],
                    "contention_group": first_group,
                    "pair_key": _pair_key(
                        left["resource_id"], right["resource_id"]
                    ),
                    "first": _node_descriptor(left),
                    "second": _node_descriptor(right),
                }
            )
    return rows


def _policy_pairs(snapshot: dict[str, Any]) -> dict[str, dict[str, Any]]:
    pairs = snapshot.get("pairs")
    if not isinstance(pairs, dict) or not pairs:
        raise ContentionExperimentError(
            "scheduler pair-model snapshot must contain a non-empty pairs object"
        )
    for key, model in pairs.items():
        if not isinstance(model, dict):
            raise ContentionExperimentError(f"contention pair {key} is malformed")
        resources = model.get("resources")
        if (
            not isinstance(resources, list)
            or len(resources) != 2
            or _pair_key(resources[0], resources[1]) != key
        ):
            raise ContentionExperimentError(
                f"contention pair {key} has inconsistent resource identity"
            )
        if not isinstance(model.get("policy"), str):
            raise ContentionExperimentError(f"contention pair {key} lacks policy")
    return pairs


def _signature(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        row["first"]["event_kind"],
        row["first"]["resource_id"],
        row["first"]["work_boundary"],
        row["first"]["feature_kind"],
        row["first"]["feature_value"],
        tuple(row["first"]["transfer_dimensions"].items()),
        row["second"]["event_kind"],
        row["second"]["resource_id"],
        row["second"]["work_boundary"],
        row["second"]["feature_kind"],
        row["second"]["feature_value"],
        tuple(row["second"]["transfer_dimensions"].items()),
    )


def _cpu_pi_contract(
    pair_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    cpu_nodes: list[dict[str, Any]] = []
    pi_nodes: list[dict[str, Any]] = []
    for row in pair_rows:
        for node in (row["first"], row["second"]):
            if node["resource_id"] == "cpu":
                cpu_nodes.append(node)
            elif node["resource_id"] == "pi_dma":
                pi_nodes.append(node)

    cpu_events = sorted({node["event_kind"] for node in cpu_nodes})
    pi_events = sorted({node["event_kind"] for node in pi_nodes})
    cpu_features = sorted(
        {node["feature_value"] for node in cpu_nodes if node["feature_value"] is not None}
    )
    pi_features = sorted(
        {node["feature_value"] for node in pi_nodes if node["feature_value"] is not None}
    )
    pi_alignments = sorted(
        {
            node["transfer_dimensions"].get("rdram_mod_16")
            for node in pi_nodes
            if "rdram_mod_16" in node["transfer_dimensions"]
        }
    )
    if not cpu_features or not pi_features:
        raise ContentionExperimentError(
            "CPU|PI opportunity lacks calibrated feature values"
        )

    production_levels = [
        {
            "level": index,
            "priority": "candidate_exact",
            "cpu_feature_kind": "bytes_rw",
            "cpu_feature_value": cpu_feature,
            "pi_bytes": pi_bytes,
            "pi_rdram_mod_16": alignment,
        }
        for index, (cpu_feature, pi_bytes, alignment) in enumerate(
            sorted(
                {
                    (
                        cpu["feature_value"],
                        pi["feature_value"],
                        pi["transfer_dimensions"].get("rdram_mod_16", 0),
                    )
                    for cpu in cpu_nodes
                    for pi in pi_nodes
                }
            )
        )
    ]

    # Bracket only PI service around the exact candidate point.  The CPU side
    # remains the production quantization shape because all current candidates
    # share it and changing CPU geometry would answer a different question.
    optional_levels: list[dict[str, Any]] = []
    next_level = len(production_levels)
    for production in production_levels:
        for numerator, denominator, label in (
            (1, 2, "pi_half_candidate_bytes"),
            (2, 1, "pi_double_candidate_bytes"),
        ):
            pi_bytes = (
                production["pi_bytes"] * numerator // denominator
            )
            if pi_bytes <= 0 or pi_bytes % 16:
                continue
            candidate = {
                "level": next_level,
                "priority": "robustness_optional",
                "purpose": label,
                "cpu_feature_kind": production["cpu_feature_kind"],
                "cpu_feature_value": production["cpu_feature_value"],
                "pi_bytes": pi_bytes,
                "pi_rdram_mod_16": production["pi_rdram_mod_16"],
            }
            if not any(
                existing["cpu_feature_value"] == candidate["cpu_feature_value"]
                and existing["pi_bytes"] == candidate["pi_bytes"]
                and existing["pi_rdram_mod_16"] == candidate["pi_rdram_mod_16"]
                for existing in production_levels + optional_levels
            ):
                optional_levels.append(candidate)
                next_level += 1

    return {
        "telemetry_tag": "CPU_PI_CONTENTION",
        "candidate_event_pair": {
            "cpu": cpu_events,
            "pi_dma": pi_events,
        },
        "modes_per_level": ["cpu_only", "pi_only", "cpu_plus_pi"],
        "minimum_samples_per_mode": 3,
        "production_levels": production_levels,
        "optional_robustness_levels": optional_levels,
        "mixed_start_contract": (
            "from a drained state, arm PI and CPU work back-to-back with no "
            "intentional dependency; preserve each resource's observed completion"
        ),
        "required_normalized_measurements": {
            "cpu_only": ["cpu_compute_observed_ticks"],
            "pi_only": ["pi_issue_to_observed_completion_ticks"],
            "cpu_plus_pi": [
                "cpu_compute_observed_ticks",
                "pi_issue_to_observed_completion_ticks",
                "wall_ticks",
            ],
        },
        "calibration_acceptance": (
            "summarize_contention_evidence derives physical_concurrent_slowdown "
            "only when every complete level overlaps at least 80% of the shorter "
            "isolated operation; otherwise scheduler serialization remains conservative"
        ),
    }


def build_contention_experiment_plan(
    plans: list[dict[str, Any]],
    scheduler_pair_models: dict[str, Any],
) -> dict[str, Any]:
    if not plans:
        raise ContentionExperimentError("at least one candidate plan is required")
    for plan in plans:
        try:
            validate_chakra_plan(plan)
        except ValueError as exc:
            raise ContentionExperimentError(f"invalid candidate plan: {exc}") from exc

    plan_ids = [plan["plan_id"] for plan in plans]
    if len(set(plan_ids)) != len(plan_ids):
        raise ContentionExperimentError("candidate plan list contains duplicates")

    profiles = {
        (
            plan["lineage"]["hardware_profile_id"],
            plan["lineage"]["calibration_revision"],
        )
        for plan in plans
    }
    if len(profiles) != 1:
        raise ContentionExperimentError(
            "candidate plans do not share one hardware profile/calibration revision"
        )

    pairs = _policy_pairs(scheduler_pair_models)
    opportunity_rows = [
        row for plan in plans for row in _opportunities(plan)
        if row["pair_key"] in pairs
    ]
    by_pair: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in opportunity_rows:
        by_pair[row["pair_key"]].append(row)

    pair_analysis: list[dict[str, Any]] = []
    experiments: list[dict[str, Any]] = []
    unresolved_not_relevant: list[str] = []
    for key, policy in sorted(pairs.items()):
        rows = by_pair.get(key, [])
        candidate_ids = sorted({row["candidate_id"] for row in rows})
        signatures = sorted({_signature(row) for row in rows}, key=repr)
        resolved = (
            policy.get("evidence_status") == "physical_measured"
            and policy.get("policy") in _RESOLVED_POLICIES
        )
        pair_analysis.append(
            {
                "pair_key": key,
                "resources": policy["resources"],
                "policy": policy["policy"],
                "evidence_status": policy.get("evidence_status"),
                "candidate_relevant": bool(rows),
                "candidate_count": len(candidate_ids),
                "candidate_ids": candidate_ids,
                "opportunity_count": len(rows),
                "distinct_opportunity_shape_count": len(signatures),
                "resolved_for_scheduler": resolved,
            }
        )
        if resolved:
            continue
        if not rows:
            unresolved_not_relevant.append(key)
            continue

        contract: dict[str, Any] | None = None
        if key == "cpu|pi_dma":
            contract = _cpu_pi_contract(rows)
        experiments.append(
            {
                "experiment_id": stable_id(
                    "contention_experiment",
                    key,
                    sorted(candidate_ids),
                    signatures,
                    CONTENTION_EXPERIMENT_SCHEMA_VERSION,
                ),
                "pair_key": key,
                "resources": policy["resources"],
                "reason": (
                    "unresolved_scheduler_pair_has_legal_candidate_overlap"
                ),
                "candidate_count": len(candidate_ids),
                "candidate_ids": candidate_ids,
                "opportunity_count": len(rows),
                "opportunity_shapes": [
                    {
                        "first": row["first"],
                        "second": row["second"],
                    }
                    for row in sorted(
                        {
                            json.dumps(
                                {"first": row["first"], "second": row["second"]},
                                sort_keys=True,
                            ): row
                            for row in rows
                        }.values(),
                        key=lambda row: json.dumps(
                            {"first": row["first"], "second": row["second"]},
                            sort_keys=True,
                        ),
                    )
                ],
                "measurement_contract": contract,
            }
        )

    # A higher-order experiment is justified only when three distinct resources
    # have nodes in one contention group and all three pairs are unordered.  Work
    # over resource buckets rather than O(nodes^3) triples.
    higher_order: list[dict[str, Any]] = []
    for plan in plans:
        ancestors = _ancestors(plan)
        grouped: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for node in plan["nodes"]:
            group = _contention_group(node)
            if group:
                grouped[group][node["resource_id"]].append(node)
        for group, resources_to_nodes in grouped.items():
            for resource_triple in combinations(sorted(resources_to_nodes), 3):
                found: dict[str, Any] | None = None
                for triple in product(
                    *(resources_to_nodes[resource] for resource in resource_triple)
                ):
                    ids = [node["plan_node_id"] for node in triple]
                    if any(
                        ids[a] in ancestors[ids[b]]
                        or ids[b] in ancestors[ids[a]]
                        for a, b in ((0, 1), (0, 2), (1, 2))
                    ):
                        continue
                    found = {
                        "candidate_id": plan["lineage"]["candidate_id"],
                        "contention_group": group,
                        "resources": list(resource_triple),
                        "event_kinds": sorted(
                            node["event_kind"] for node in triple
                        ),
                    }
                    break
                if found is not None:
                    higher_order.append(found)

    profile_id, revision_id = next(iter(profiles))
    return {
        "artifact_kind": CONTENTION_EXPERIMENT_KIND,
        "schema_version": CONTENTION_EXPERIMENT_SCHEMA_VERSION,
        "experiment_plan_id": stable_id(
            "contention_experiment",
            "plan",
            sorted(plan_ids),
            scheduler_pair_models,
            CONTENTION_EXPERIMENT_SCHEMA_VERSION,
        ),
        "hardware_profile_id": profile_id,
        "calibration_revision": revision_id,
        "candidate_plan_ids": sorted(plan_ids),
        "candidate_ids": sorted(
            plan["lineage"]["candidate_id"] for plan in plans
        ),
        "scheduler_pair_models_snapshot": scheduler_pair_models,
        "pair_analysis": pair_analysis,
        "recommended_experiments": experiments,
        "unresolved_pairs_without_candidate_overlap": unresolved_not_relevant,
        "higher_order_candidate_overlap": {
            "count": len(higher_order),
            "cases": higher_order,
            "experiment_required": bool(higher_order),
        },
        "status": (
            "physical_experiment_required"
            if experiments
            else "scheduler_contention_sufficient_for_candidates"
        ),
        "physical_execution": "not_performed",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plan", action="append", required=True, help="Chakra plan JSON; repeat"
    )
    parser.add_argument(
        "--pair-models",
        required=True,
        help="JSON containing scheduler_pair_models or a wrapper field of that name",
    )
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)

    pair_document = load_json(args.pair_models)
    pair_models = pair_document.get("scheduler_pair_models", pair_document)
    artifact = build_contention_experiment_plan(
        [load_json(path) for path in args.plan],
        pair_models,
    )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(artifact, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "experiment_plan_id": artifact["experiment_plan_id"],
                "status": artifact["status"],
                "recommended_experiment_count": len(
                    artifact["recommended_experiments"]
                ),
                "output": str(output),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
