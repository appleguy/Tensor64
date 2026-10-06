"""Whole-model candidate manifests for prospective Tensor64 architectures.

The manifest is intentionally timing-free.  It captures enough model geometry,
operation multiplicity, weight residency, and state growth to derive per-token
resource accounting before a trained checkpoint or complete executable exists.
"""

from __future__ import annotations

import argparse
import copy
import json
from collections import Counter
from pathlib import Path
from typing import Any

from .ids import stable_id
from .manifests import load_json


MODEL_CANDIDATE_KIND = "tensor64_model_candidate_manifest"
MODEL_CANDIDATE_SCHEMA_VERSION = 1

_LOAD_POLICIES = {"per_invocation", "per_token", "sequence_resident"}
_PLAN_STATUSES = {"mapped", "shape_only"}
_STATE_KINDS = {"recurrent", "kv_cache", "convolution", "other"}


class ModelCandidateError(ValueError):
    """Raised when a whole-model candidate manifest is inconsistent."""


def _dict(value: Any, field: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ModelCandidateError(f"{field} must be an object")
    return value


def _list(value: Any, field: str, *, nonempty: bool = False) -> list[Any]:
    if not isinstance(value, list) or (nonempty and not value):
        suffix = " non-empty" if nonempty else ""
        raise ModelCandidateError(f"{field} must be a{suffix} array")
    return value


def _string(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise ModelCandidateError(f"{field} must be a non-empty string")
    return value


def _nonnegative_int(value: Any, field: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ModelCandidateError(f"{field} must be a non-negative integer")
    return value


def _positive_int(value: Any, field: str) -> int:
    value = _nonnegative_int(value, field)
    if value == 0:
        raise ModelCandidateError(f"{field} must be positive")
    return value


def _stable(value: Any, kind: str, field: str) -> str:
    value = _string(value, field)
    prefix = f"t64:{kind}:v1:"
    if not value.startswith(prefix) or len(value) != len(prefix) + 24:
        raise ModelCandidateError(f"{field} must be a stable {kind} ID")
    try:
        int(value[len(prefix):], 16)
    except ValueError as exc:
        raise ModelCandidateError(f"{field} must be a stable {kind} ID") from exc
    return value


def _identity_payload(doc: dict[str, Any]) -> dict[str, Any]:
    """Return semantic/hardware-facing fields that define candidate identity.

    Plan and roofline bindings are intentionally excluded.  A prospective model
    candidate must retain its identity when a shape-only operation later becomes
    mapped; the plan/roofline artifacts have their own stable identities.
    """
    operations = [
        {
            key: operation[key]
            for key in (
                "role",
                "semantic_op_id",
                "invocations_per_token",
                "shape",
                "weight_set_ids",
            )
        }
        for operation in doc["operations"]
    ]
    return {
        "model_revision_id": doc["model_revision_id"],
        "architecture": doc["architecture"],
        "numerics": doc["numerics"],
        "operations": operations,
        "weight_sets": doc["weight_sets"],
        "memory": doc["memory"],
    }


def expected_candidate_id(doc: dict[str, Any]) -> str:
    return stable_id("model_candidate", _identity_payload(doc))


def _validate_architecture(doc: dict[str, Any]) -> None:
    architecture = _dict(doc.get("architecture"), "architecture")
    _string(architecture.get("family"), "architecture.family")
    layer_count = _positive_int(
        architecture.get("logical_layer_count"), "architecture.logical_layer_count"
    )
    _positive_int(architecture.get("hidden_size"), "architecture.hidden_size")
    _positive_int(architecture.get("vocabulary_size"), "architecture.vocabulary_size")
    _positive_int(architecture.get("context_length"), "architecture.context_length")

    groups = _list(
        architecture.get("block_groups"), "architecture.block_groups", nonempty=True
    )
    names: set[str] = set()
    logical_total = 0
    for index, item in enumerate(groups):
        group = _dict(item, f"architecture.block_groups[{index}]")
        name = _string(group.get("name"), f"architecture.block_groups[{index}].name")
        if name in names:
            raise ModelCandidateError(f"duplicate block-group name {name!r}")
        names.add(name)
        logical = _positive_int(
            group.get("logical_block_count"),
            f"architecture.block_groups[{index}].logical_block_count",
        )
        unique = _positive_int(
            group.get("unique_parameter_sets"),
            f"architecture.block_groups[{index}].unique_parameter_sets",
        )
        if unique > logical:
            raise ModelCandidateError(
                f"architecture.block_groups[{index}] has more unique parameter sets "
                "than logical blocks"
            )
        _string(group.get("mixer"), f"architecture.block_groups[{index}].mixer")
        ffn = group.get("ffn_hidden_size")
        if ffn is not None:
            _positive_int(ffn, f"architecture.block_groups[{index}].ffn_hidden_size")
        logical_total += logical
    if logical_total != layer_count:
        raise ModelCandidateError(
            "architecture.logical_layer_count does not equal block-group logical total"
        )


def _validate_numerics(doc: dict[str, Any]) -> None:
    numerics = _dict(doc.get("numerics"), "numerics")
    for name, maximum in (
        ("weight_bits", 32),
        ("activation_bits", 32),
        ("accumulator_bits", 64),
    ):
        value = _positive_int(numerics.get(name), f"numerics.{name}")
        if value > maximum:
            raise ModelCandidateError(f"numerics.{name} exceeds supported schema range")
    _string(numerics.get("weight_scale_policy"), "numerics.weight_scale_policy")
    group_size = numerics.get("weight_group_size")
    if group_size is not None:
        _positive_int(group_size, "numerics.weight_group_size")
    _string(numerics.get("weight_format"), "numerics.weight_format")
    _string(numerics.get("activation_format"), "numerics.activation_format")


def _validate_weight_sets(doc: dict[str, Any]) -> dict[str, dict[str, Any]]:
    rows = _list(doc.get("weight_sets"), "weight_sets", nonempty=True)
    by_id: dict[str, dict[str, Any]] = {}
    for index, item in enumerate(rows):
        row = _dict(item, f"weight_sets[{index}]")
        weight_id = _string(row.get("weight_set_id"), f"weight_sets[{index}].weight_set_id")
        if weight_id in by_id:
            raise ModelCandidateError(f"duplicate weight_set_id {weight_id!r}")
        policy = _string(row.get("load_policy"), f"weight_sets[{index}].load_policy")
        if policy not in _LOAD_POLICIES:
            raise ModelCandidateError(
                f"weight_sets[{index}].load_policy must be one of {sorted(_LOAD_POLICIES)}"
            )
        total = _positive_int(row.get("total_bytes"), f"weight_sets[{index}].total_bytes")
        residency = _dict(
            row.get("runtime_residency"),
            f"weight_sets[{index}].runtime_residency",
        )
        classes = {
            "cartridge_bytes": _nonnegative_int(
                residency.get("cartridge_bytes"),
                f"weight_sets[{index}].runtime_residency.cartridge_bytes",
            ),
            "rdram_pinned_bytes": _nonnegative_int(
                residency.get("rdram_pinned_bytes"),
                f"weight_sets[{index}].runtime_residency.rdram_pinned_bytes",
            ),
            "rdram_reusable_bytes": _nonnegative_int(
                residency.get("rdram_reusable_bytes"),
                f"weight_sets[{index}].runtime_residency.rdram_reusable_bytes",
            ),
        }
        if sum(classes.values()) != total:
            raise ModelCandidateError(
                f"weight_sets[{index}] runtime residency classes do not sum to total_bytes"
            )
        bytes_per_load = _nonnegative_int(
            row.get("cartridge_bytes_per_load"),
            f"weight_sets[{index}].cartridge_bytes_per_load",
        )
        if bytes_per_load > total:
            raise ModelCandidateError(
                f"weight_sets[{index}].cartridge_bytes_per_load exceeds total_bytes"
            )
        by_id[weight_id] = row
    return by_id


def _validate_operations(
    doc: dict[str, Any], weight_sets: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    rows = _list(doc.get("operations"), "operations", nonempty=True)
    roles: set[str] = set()
    for index, item in enumerate(rows):
        row = _dict(item, f"operations[{index}]")
        role = _string(row.get("role"), f"operations[{index}].role")
        if role in roles:
            raise ModelCandidateError(f"duplicate operation role {role!r}")
        roles.add(role)
        _stable(
            row.get("semantic_op_id"),
            "semantic_op",
            f"operations[{index}].semantic_op_id",
        )
        _positive_int(
            row.get("invocations_per_token"),
            f"operations[{index}].invocations_per_token",
        )

        binding = _dict(row.get("plan_binding"), f"operations[{index}].plan_binding")
        status = _string(
            binding.get("status"), f"operations[{index}].plan_binding.status"
        )
        if status not in _PLAN_STATUSES:
            raise ModelCandidateError(
                f"operations[{index}].plan_binding.status must be one of "
                f"{sorted(_PLAN_STATUSES)}"
            )
        plan_id = binding.get("plan_id")
        roofline_id = binding.get("roofline_id")
        if status == "mapped":
            _stable(plan_id, "plan", f"operations[{index}].plan_binding.plan_id")
            _stable(
                roofline_id,
                "roofline",
                f"operations[{index}].plan_binding.roofline_id",
            )
        elif plan_id is not None or roofline_id is not None:
            raise ModelCandidateError(
                f"operations[{index}] shape_only binding must use null plan/roofline IDs"
            )

        shape = _dict(row.get("shape"), f"operations[{index}].shape")
        if not shape:
            raise ModelCandidateError(f"operations[{index}].shape must not be empty")
        for dimension, value in shape.items():
            _positive_int(value, f"operations[{index}].shape.{dimension}")

        refs = _list(row.get("weight_set_ids"), f"operations[{index}].weight_set_ids")
        if len(set(refs)) != len(refs):
            raise ModelCandidateError(
                f"operations[{index}].weight_set_ids contains duplicates"
            )
        unknown = sorted(set(refs) - set(weight_sets))
        if unknown:
            raise ModelCandidateError(
                f"operations[{index}] references unknown weight sets: {unknown}"
            )
    return rows


def _validate_memory(doc: dict[str, Any]) -> list[dict[str, Any]]:
    memory = _dict(doc.get("memory"), "memory")
    _nonnegative_int(memory.get("transient_peak_bytes"), "memory.transient_peak_bytes")
    _nonnegative_int(memory.get("reserved_rdram_bytes"), "memory.reserved_rdram_bytes")
    state = _list(memory.get("state_tensors"), "memory.state_tensors")
    names: set[str] = set()
    for index, item in enumerate(state):
        row = _dict(item, f"memory.state_tensors[{index}]")
        name = _string(row.get("name"), f"memory.state_tensors[{index}].name")
        if name in names:
            raise ModelCandidateError(f"duplicate state tensor name {name!r}")
        names.add(name)
        kind = _string(row.get("kind"), f"memory.state_tensors[{index}].kind")
        if kind not in _STATE_KINDS:
            raise ModelCandidateError(
                f"memory.state_tensors[{index}].kind must be one of "
                f"{sorted(_STATE_KINDS)}"
            )
        _nonnegative_int(
            row.get("fixed_bytes"), f"memory.state_tensors[{index}].fixed_bytes"
        )
        per_position = _nonnegative_int(
            row.get("bytes_per_position"),
            f"memory.state_tensors[{index}].bytes_per_position",
        )
        max_positions = _positive_int(
            row.get("max_positions"), f"memory.state_tensors[{index}].max_positions"
        )
        if per_position and max_positions > _positive_int(
            doc["architecture"]["context_length"], "architecture.context_length"
        ):
            raise ModelCandidateError(
                f"memory.state_tensors[{index}].max_positions exceeds context_length"
            )
    return state


def derive_accounting(doc: dict[str, Any]) -> dict[str, Any]:
    """Derive exact manifest-level token and memory accounting."""
    weight_sets = {row["weight_set_id"]: row for row in doc["weight_sets"]}
    refs: dict[str, int] = Counter()
    operation_invocations = 0
    for operation in doc["operations"]:
        count = operation["invocations_per_token"]
        operation_invocations += count
        for weight_id in operation["weight_set_ids"]:
            refs[weight_id] += count

    cartridge_per_token = 0
    sequence_load_cartridge = 0
    for weight_id, weight in weight_sets.items():
        bytes_per_load = weight["cartridge_bytes_per_load"]
        if bytes_per_load and refs[weight_id] == 0:
            raise ModelCandidateError(
                f"loadable weight set {weight_id!r} is not referenced by an operation"
            )
        policy = weight["load_policy"]
        if policy == "per_invocation":
            cartridge_per_token += bytes_per_load * refs[weight_id]
        elif policy == "per_token":
            cartridge_per_token += bytes_per_load if refs[weight_id] else 0
        else:
            sequence_load_cartridge += bytes_per_load if refs[weight_id] else 0

    fixed_state = 0
    max_state = 0
    for tensor in doc["memory"]["state_tensors"]:
        fixed = tensor["fixed_bytes"]
        fixed_state += fixed
        max_state += fixed + tensor["bytes_per_position"] * tensor["max_positions"]

    cartridge_resident = sum(
        row["runtime_residency"]["cartridge_bytes"] for row in doc["weight_sets"]
    )
    pinned = sum(
        row["runtime_residency"]["rdram_pinned_bytes"] for row in doc["weight_sets"]
    )
    reusable = sum(
        row["runtime_residency"]["rdram_reusable_bytes"] for row in doc["weight_sets"]
    )
    unique_weight_bytes = sum(row["total_bytes"] for row in doc["weight_sets"])
    transient = doc["memory"]["transient_peak_bytes"]
    reserved = doc["memory"]["reserved_rdram_bytes"]

    return {
        "logical_layer_count": doc["architecture"]["logical_layer_count"],
        "unique_block_parameter_sets": sum(
            row["unique_parameter_sets"]
            for row in doc["architecture"]["block_groups"]
        ),
        "operation_invocations_per_token": operation_invocations,
        "unique_weight_bytes": unique_weight_bytes,
        "cartridge_resident_weight_bytes": cartridge_resident,
        "steady_state_cartridge_bytes_per_token": cartridge_per_token,
        "sequence_load_cartridge_bytes": sequence_load_cartridge,
        "rdram_pinned_weight_bytes": pinned,
        "rdram_reusable_weight_bytes": reusable,
        "persistent_state_fixed_bytes": fixed_state,
        "persistent_state_max_context_bytes": max_state,
        "transient_peak_bytes": transient,
        "reserved_rdram_bytes": reserved,
        "max_context_resident_plus_transient_bytes": (
            pinned + reusable + max_state + transient + reserved
        ),
    }


def _validate_training(doc: dict[str, Any]) -> None:
    training = _dict(doc.get("training"), "training")
    _positive_int(training.get("parameter_count"), "training.parameter_count")
    _positive_int(
        training.get("active_parameter_count_per_token"),
        "training.active_parameter_count_per_token",
    )
    _string(training.get("status"), "training.status")
    tokenizer = training.get("tokenizer_id")
    if tokenizer is not None:
        _string(tokenizer, "training.tokenizer_id")


def validate_model_candidate_manifest(doc: dict[str, Any]) -> None:
    if doc.get("artifact_kind") != MODEL_CANDIDATE_KIND:
        raise ModelCandidateError("unsupported model-candidate artifact kind")
    if doc.get("schema_version") != MODEL_CANDIDATE_SCHEMA_VERSION:
        raise ModelCandidateError("unsupported model-candidate schema version")

    _stable(doc.get("model_id"), "model", "model_id")
    _stable(doc.get("model_revision_id"), "model_revision", "model_revision_id")
    _string(doc.get("name"), "name")

    _validate_architecture(doc)
    _validate_numerics(doc)
    weight_sets = _validate_weight_sets(doc)
    _validate_operations(doc, weight_sets)
    _validate_memory(doc)
    _validate_training(doc)

    candidate_id = _stable(
        doc.get("candidate_id"), "model_candidate", "candidate_id"
    )
    if candidate_id != expected_candidate_id(doc):
        raise ModelCandidateError(
            "candidate_id is not deterministic for model revision and hardware-facing spec"
        )

    expected_accounting = derive_accounting(doc)
    if doc.get("derived_accounting") != expected_accounting:
        raise ModelCandidateError(
            "derived_accounting does not reproduce from manifest semantics"
        )


def build_model_candidate_manifest(spec: dict[str, Any]) -> dict[str, Any]:
    """Finalize a candidate spec with deterministic ID and derived accounting."""
    doc = copy.deepcopy(spec)
    doc["artifact_kind"] = MODEL_CANDIDATE_KIND
    doc["schema_version"] = MODEL_CANDIDATE_SCHEMA_VERSION
    doc["candidate_id"] = expected_candidate_id(doc)
    doc["derived_accounting"] = derive_accounting(doc)
    validate_model_candidate_manifest(doc)
    return doc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, help="candidate spec JSON")
    parser.add_argument("--output", required=True, help="final manifest JSON")
    args = parser.parse_args(argv)

    manifest = build_model_candidate_manifest(load_json(args.spec))
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "candidate_id": manifest["candidate_id"],
                "family": manifest["architecture"]["family"],
                "cartridge_bytes_per_token": manifest["derived_accounting"][
                    "steady_state_cartridge_bytes_per_token"
                ],
                "max_context_resident_plus_transient_bytes": manifest[
                    "derived_accounting"
                ]["max_context_resident_plus_transient_bytes"],
                "output": str(output),
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
