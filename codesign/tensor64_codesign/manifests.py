"""Dependency-free validation for Tensor64-owned resource/layout overlays."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

REQUIRED_RESOURCE_IDS = {
    "cpu", "rsp", "rdram", "rsp_dmem", "rsp_imem",
    "sp_dma", "pi_dma", "cartridge",
}
PROFILE_KINDS = {"physical", "emulator"}


class ManifestError(ValueError):
    pass


def load_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ManifestError(f"{path}: top-level JSON value must be an object")
    return value


def _require(obj: dict[str, Any], key: str, context: str) -> Any:
    if key not in obj:
        raise ManifestError(f"{context}: missing required field {key!r}")
    return obj[key]


def validate_resource_manifest(doc: dict[str, Any]) -> None:
    if _require(doc, "schema_version", "resource manifest") != 1:
        raise ManifestError("resource manifest: schema_version must be 1")

    profile = _require(doc, "hardware_profile", "resource manifest")
    if not isinstance(profile, dict):
        raise ManifestError("resource manifest: hardware_profile must be an object")
    _require(profile, "hardware_profile_id", "hardware_profile")
    kind = _require(profile, "profile_kind", "hardware_profile")
    if kind not in PROFILE_KINDS:
        raise ManifestError(f"hardware_profile: invalid profile_kind {kind!r}")
    provenance = _require(profile, "provenance", "hardware_profile")
    if not isinstance(provenance, dict):
        raise ManifestError("hardware_profile: provenance must be an object")
    _require(provenance, "source", "hardware_profile.provenance")
    _require(provenance, "status", "hardware_profile.provenance")
    for dimension in ("pi_profile", "rdram_profile"):
        value = _require(profile, dimension, "hardware_profile")
        if not isinstance(value, dict):
            raise ManifestError(f"hardware_profile: {dimension} must be an object")
        _require(value, "id", f"hardware_profile.{dimension}")
        _require(value, "revision", f"hardware_profile.{dimension}")
    _require(profile, "calibration_revision", "hardware_profile")

    resources = _require(doc, "resources", "resource manifest")
    if not isinstance(resources, list) or not resources:
        raise ManifestError("resource manifest: resources must be a non-empty array")
    by_id: dict[str, dict[str, Any]] = {}
    for index, resource in enumerate(resources):
        if not isinstance(resource, dict):
            raise ManifestError(f"resources[{index}] must be an object")
        resource_id = _require(resource, "id", f"resources[{index}]")
        if resource_id in by_id:
            raise ManifestError(f"duplicate resource id {resource_id!r}")
        by_id[resource_id] = resource
        constraints = resource.get("constraints", {})
        if not isinstance(constraints, dict):
            raise ManifestError(f"resource {resource_id}: constraints must be an object")
        for numeric in ("capacity_bytes", "alignment_bytes"):
            if numeric in constraints and (
                not isinstance(constraints[numeric], int) or constraints[numeric] <= 0
            ):
                raise ManifestError(
                    f"resource {resource_id}: {numeric} must be a positive integer"
                )

    missing = sorted(REQUIRED_RESOURCE_IDS - set(by_id))
    if missing:
        raise ManifestError(f"resource manifest missing required resources: {missing}")

    for dma_id in ("sp_dma", "pi_dma"):
        dma = by_id[dma_id]
        for endpoint in ("src", "dst"):
            target = _require(dma, endpoint, f"resource {dma_id}")
            if target not in by_id:
                raise ManifestError(
                    f"resource {dma_id}: {endpoint} references unknown resource {target!r}"
                )

    groups = _require(doc, "contention_groups", "resource manifest")
    if not isinstance(groups, list):
        raise ManifestError("resource manifest: contention_groups must be an array")
    group_ids: set[str] = set()
    for index, group in enumerate(groups):
        if not isinstance(group, dict):
            raise ManifestError(f"contention_groups[{index}] must be an object")
        group_id = _require(group, "id", f"contention_groups[{index}]")
        if group_id in group_ids:
            raise ManifestError(f"duplicate contention group id {group_id!r}")
        group_ids.add(group_id)
        members = _require(group, "resources", f"contention group {group_id}")
        if not isinstance(members, list) or not members:
            raise ManifestError(f"contention group {group_id}: resources must be non-empty")
        unknown = sorted(set(members) - set(by_id))
        if unknown:
            raise ManifestError(
                f"contention group {group_id}: unknown resources {unknown}"
            )

    refs = _require(doc, "calibration_references", "resource manifest")
    if not isinstance(refs, list):
        raise ManifestError("resource manifest: calibration_references must be an array")
    for index, ref in enumerate(refs):
        if not isinstance(ref, dict):
            raise ManifestError(f"calibration_references[{index}] must be an object")
        _require(ref, "id", f"calibration_references[{index}]")
        _require(ref, "kind", f"calibration_references[{index}]")
        _require(ref, "status", f"calibration_references[{index}]")


def validate_layout_overlay(doc: dict[str, Any]) -> None:
    if _require(doc, "schema_version", "layout overlay") != 1:
        raise ManifestError("layout overlay: schema_version must be 1")
    _require(doc, "model_id", "layout overlay")
    _require(doc, "model_revision", "layout overlay")
    bindings = _require(doc, "bindings", "layout overlay")
    if not isinstance(bindings, list) or not bindings:
        raise ManifestError("layout overlay: bindings must be a non-empty array")

    seen_layouts: set[str] = set()
    seen_tensors: set[str] = set()
    for index, binding in enumerate(bindings):
        if not isinstance(binding, dict):
            raise ManifestError(f"bindings[{index}] must be an object")
        context = f"bindings[{index}]"
        layout_id = _require(binding, "layout_id", context)
        tensor_id = _require(binding, "tensor_id", context)
        _require(binding, "semantic_op_id", context)
        if layout_id in seen_layouts:
            raise ManifestError(f"duplicate layout_id {layout_id!r}")
        if tensor_id in seen_tensors:
            raise ManifestError(f"duplicate tensor_id binding {tensor_id!r}")
        seen_layouts.add(layout_id)
        seen_tensors.add(tensor_id)

        pack = _require(binding, "pack", context)
        if not isinstance(pack, dict):
            raise ManifestError(f"{context}.pack must be an object")
        _require(pack, "format", f"{context}.pack")
        sha256 = _require(pack, "sha256", f"{context}.pack")
        if not isinstance(sha256, str) or len(sha256) != 64:
            raise ManifestError(f"{context}.pack.sha256 must be 64 hex characters")
        try:
            int(sha256, 16)
        except ValueError as exc:
            raise ManifestError(f"{context}.pack.sha256 is not hexadecimal") from exc

        byte_range = _require(binding, "byte_range", context)
        if not isinstance(byte_range, dict):
            raise ManifestError(f"{context}.byte_range must be an object")
        offset = _require(byte_range, "offset", f"{context}.byte_range")
        length = _require(byte_range, "length", f"{context}.byte_range")
        if not isinstance(offset, int) or offset < 0:
            raise ManifestError(f"{context}.byte_range.offset must be >= 0")
        if not isinstance(length, int) or length <= 0:
            raise ManifestError(f"{context}.byte_range.length must be > 0")

        quant = _require(binding, "quantization", context)
        if not isinstance(quant, dict):
            raise ManifestError(f"{context}.quantization must be an object")
        _require(quant, "representation", f"{context}.quantization")
        group_size = _require(quant, "group_size", f"{context}.quantization")
        if not isinstance(group_size, int) or group_size <= 0:
            raise ManifestError(f"{context}.quantization.group_size must be > 0")

        packing = _require(binding, "packing", context)
        if not isinstance(packing, dict):
            raise ManifestError(f"{context}.packing must be an object")
        slab_count = _require(packing, "slab_count", f"{context}.packing")
        slab_bytes = _require(packing, "slab_bytes", f"{context}.packing")
        code_bytes = _require(packing, "code_bytes_per_slab", f"{context}.packing")
        slab_rows = _require(packing, "slab_rows", f"{context}.packing")
        for key, value in (
            ("slab_count", slab_count),
            ("slab_bytes", slab_bytes),
            ("code_bytes_per_slab", code_bytes),
            ("slab_rows", slab_rows),
        ):
            if not isinstance(value, int) or value <= 0:
                raise ManifestError(f"{context}.packing.{key} must be > 0")
        if length != slab_count * slab_bytes:
            raise ManifestError(
                f"{context}: byte range length {length} != slab_count*slab_bytes "
                f"({slab_count * slab_bytes})"
            )
        if code_bytes > slab_bytes:
            raise ManifestError(f"{context}: code bytes exceed slab bytes")
