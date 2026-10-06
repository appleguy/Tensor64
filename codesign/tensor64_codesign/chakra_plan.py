"""Materialize a Tensor64 projection mapping as a Chakra execution-plan DAG.

This module emits dependency/resource plans only. It intentionally leaves all
Chakra timing fields at their protobuf defaults; calibration and measurements
belong in separate Tensor64 and Perfetto artifacts.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, BinaryIO

from .chakra_proto.et_def_pb2 import (  # type: ignore[import-not-found]
    COMP_NODE,
    MEM_LOAD_NODE,
    MEM_STORE_NODE,
    AttributeProto,
    GlobalMetadata,
    Node,
)
from .ids import stable_id
from .manifests import load_json
from .timeloop_adapter import (
    DEFAULT_PROFILE,
    TimeloopAdapterError,
    validate_mapping_candidates,
)


PLAN_SCHEMA_VERSION = 1
CHAKRA_PACKAGE_VERSION = "1.0.0"
CHAKRA_SOURCE_REVISION = "9ff3e3e2f276b4c0554a83f8747bf00b2786fa85"
EXPECTED_MAPPING_KIND = "tensor64_timeloop_v4_projection_export"
PLAN_KIND = "tensor64_execution_plan"
RESOURCE_IDS = frozenset({"cpu", "pi_dma", "sp_dma", "rsp"})
CHAKRA_TYPES = {
    "MEM_LOAD_NODE": MEM_LOAD_NODE,
    "MEM_STORE_NODE": MEM_STORE_NODE,
    "COMP_NODE": COMP_NODE,
}


class ChakraPlanError(ValueError):
    """Raised when mapping evidence cannot form a complete Chakra plan."""


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _tensor_id(*components: Any) -> str:
    return stable_id("tensor", *components)


def _single_io(tensor_id: str, shape: list[int], dtype: str) -> dict[str, Any]:
    return {"values": [tensor_id], "shapes": [shape], "types": [dtype]}


def _attribute(name: str, value: Any) -> AttributeProto:
    result = AttributeProto(name=name)
    if isinstance(value, bool):
        result.bool_val = value
    elif isinstance(value, int):
        if value < 0:
            result.int64_val = value
        else:
            result.uint64_val = value
    elif isinstance(value, str):
        result.string_val = value
    elif isinstance(value, list) and all(isinstance(item, str) for item in value):
        result.string_list.values.extend(value)
    else:
        raise ChakraPlanError(f"unsupported Chakra attribute value for {name}: {value!r}")
    return result


def _validate_manifest(manifest: dict[str, Any], candidate: dict[str, Any]) -> None:
    if manifest.get("artifact_kind") != EXPECTED_MAPPING_KIND:
        raise ChakraPlanError("mapping bundle is not a Tensor64 Timeloop projection export")
    for key in ("contract", "workload", "hardware", "kernel", "validation"):
        if not isinstance(manifest.get(key), dict):
            raise ChakraPlanError(f"mapping bundle is missing its {key} record")
    if candidate not in manifest.get("candidates", []):
        raise ChakraPlanError("candidate is not present in the mapping bundle")

    required_ids = (
        "candidate_id",
        "mapping_id",
        "model_revision_id",
        "semantic_op_id",
        "layout_id",
        "kernel_id",
        "hardware_profile_id",
        "calibration_revision",
    )
    for key in required_ids:
        if not isinstance(candidate.get(key), str) or not candidate[key]:
            raise ChakraPlanError(f"candidate is missing stable lineage field {key}")
    for key in ("model_revision_id", "semantic_op_id", "layout_id", "kernel_id", "hardware_profile_id", "calibration_revision"):
        manifest_value = (
            manifest["hardware"].get(key)
            if key in ("hardware_profile_id", "calibration_revision")
            else manifest["workload"].get(key)
            if key in ("model_revision_id", "semantic_op_id", "layout_id")
            else manifest["kernel"].get(key)
        )
        if manifest_value != candidate[key]:
            raise ChakraPlanError(f"candidate lineage disagrees with bundle field {key}")

    contention_groups = manifest["hardware"].get("contention_groups")
    rdram_group_id = manifest["hardware"].get("rdram_contention_group_id")
    if not isinstance(contention_groups, list) or not isinstance(rdram_group_id, str):
        raise ChakraPlanError("mapping bundle is missing resource-owned contention groups")
    matching_groups = [
        group for group in contention_groups
        if isinstance(group, dict)
        and group.get("id") == rdram_group_id
        and isinstance(group.get("resources"), list)
        and {"cpu", "sp_dma", "pi_dma"}.issubset(set(group["resources"]))
    ]
    if len(matching_groups) != 1:
        raise ChakraPlanError("mapping bundle has no unique RDRAM service contention group")

    try:
        kernel = manifest["kernel"]
        contract = manifest["contract"]
        geometry_fields = (
            "rows_per_weight_chunk",
            "weight_buffer_count",
            "weight_buffer_bytes_each",
            "activation_buffer_count",
            "activation_buffer_bytes_each",
            "output_buffer_count",
            "output_buffer_bytes_each",
            "reserved_state_bytes",
            "vector_constant_bytes",
            "rsp_dmem_allocation_bytes",
        )
        for key in geometry_fields:
            value = kernel.get(key)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ChakraPlanError(f"RSP kernel geometry field {key} must be a positive integer")
        if kernel["weight_buffer_count"] != 2:
            raise ChakraPlanError("Chakra plan currently requires the audited two-buffer weight prefetch")
        group_size = contract["group_size"]
        resident_rows = kernel["rows_per_weight_chunk"]
        expected_buffers = {
            "weight_buffer_bytes_each": resident_rows * group_size // 2,
            "activation_buffer_bytes_each": group_size * 2,
            "output_buffer_bytes_each": resident_rows * 4,
        }
        if group_size % 2 or any(kernel[key] != value for key, value in expected_buffers.items()):
            raise ChakraPlanError("RSP kernel buffer geometry disagrees with projection tensor shapes")
        allocated_state_bytes = sum(
            kernel[f"{name}_buffer_count"] * kernel[f"{name}_buffer_bytes_each"]
            for name in ("activation", "weight", "output")
        )
        if allocated_state_bytes != kernel["reserved_state_bytes"]:
            raise ChakraPlanError("RSP kernel buffer allocation disagrees with its reserved state")
        source_dmem_bytes = kernel.get(
            "rsp_dmem_source_allocation_bytes", kernel["rsp_dmem_allocation_bytes"]
        )
        if kernel["reserved_state_bytes"] + kernel["vector_constant_bytes"] != source_dmem_bytes:
            raise ChakraPlanError("RSP kernel allocation disagrees with its buffers and constants")
        linked_dmem_bytes = kernel.get("rsp_dmem_linked_bytes")
        linked_imem_bytes = kernel.get("rsp_imem_linked_bytes")
        for field, value in (
            ("rsp_dmem_linked_bytes", linked_dmem_bytes),
            ("rsp_imem_linked_bytes", linked_imem_bytes),
        ):
            if value is not None and (
                not isinstance(value, int) or isinstance(value, bool) or value <= 0
            ):
                raise ChakraPlanError(f"linked RSP section field {field} must be a positive integer")
        expected_dmem_bytes = max(
            source_dmem_bytes,
            linked_dmem_bytes if linked_dmem_bytes is not None else 0,
        )
        if kernel["rsp_dmem_allocation_bytes"] != expected_dmem_bytes:
            raise ChakraPlanError("RSP DMEM total disagrees with source and linked ELF footprints")
        if linked_dmem_bytes is not None and linked_dmem_bytes > manifest["hardware"]["rsp_dmem_capacity_bytes"]:
            raise ChakraPlanError("linked RSP DMEM sections exceed the hardware capacity")
        if linked_imem_bytes is not None and linked_imem_bytes > manifest["hardware"]["rsp_imem_capacity_bytes"]:
            raise ChakraPlanError("linked RSP IMEM sections exceed the hardware capacity")
        for field, value in (
            ("rsp_dmem_linked_bytes", linked_dmem_bytes),
            ("rsp_imem_linked_bytes", linked_imem_bytes),
        ):
            if field in manifest["hardware"] and manifest["hardware"][field] != value:
                raise ChakraPlanError(f"hardware profile and kernel disagree on {field}")
        validate_mapping_candidates(
            [candidate],
            contract=manifest["contract"],
            kernel=manifest["kernel"],
            dmem_capacity=manifest["hardware"]["rsp_dmem_capacity_bytes"],
            rdram_capacity=manifest["hardware"]["rdram_capacity_bytes"],
        )
    except (KeyError, TimeloopAdapterError) as exc:
        raise ChakraPlanError(f"candidate mapping is not resource/accounting legal: {exc}") from exc


class _PlanBuilder:
    def __init__(self, manifest: dict[str, Any], candidate: dict[str, Any]):
        _validate_manifest(manifest, candidate)
        self.manifest = manifest
        self.candidate = candidate
        self.contract = manifest["contract"]
        self.workload = manifest["workload"]
        self.hardware = manifest["hardware"]
        self.rdram_contention_group = self.hardware["rdram_contention_group_id"]
        self.kernel = manifest["kernel"]
        self.mapping = candidate["mapping"]
        self.command_rows = self.mapping["command_rows"]
        self.command_count = candidate["accounting"]["rsp_command_count"]
        self.resident_rows = self.kernel["rows_per_weight_chunk"]
        self.weight_buffer_bytes = self.kernel["weight_buffer_bytes_each"]
        self.activation_buffer_bytes = self.kernel["activation_buffer_bytes_each"]
        self.output_buffer_bytes = self.kernel["output_buffer_bytes_each"]
        self.weight_buffer_count = self.kernel["weight_buffer_count"]
        self.chunks_per_command = self.command_rows // self.resident_rows
        self.plan_id = stable_id("plan", candidate["candidate_id"], PLAN_SCHEMA_VERSION)
        self.nodes: list[dict[str, Any]] = []
        self.node_by_id: dict[str, dict[str, Any]] = {}
        self.last_sp_dma: str | None = None
        self.previous_command_last_output: str | None = None
        self.all_output_dma_ids: list[str] = []
        self.all_rsp_compute_ids: list[str] = []
        self.output_tensor_ids: list[str] = []
        self.dma_totals: dict[str, int] = defaultdict(int)
        self.compute_mac_count = 0

    def add_node(
        self,
        *,
        logical_key: str,
        name: str,
        node_type: str,
        event_kind: str,
        resource_id: str,
        data_deps: list[str] | None = None,
        ctrl_deps: list[str] | None = None,
        buffer_id: str | None = None,
        src_space: str | None = None,
        dst_space: str | None = None,
        byte_count: int | None = None,
        bytes_read: int | None = None,
        bytes_written: int | None = None,
        inputs: dict[str, Any] | None = None,
        outputs: dict[str, Any] | None = None,
        extra_attrs: dict[str, Any] | None = None,
    ) -> str:
        if resource_id not in RESOURCE_IDS:
            raise ChakraPlanError(f"unknown Tensor64 plan resource: {resource_id}")
        node_id = stable_id("plan_node", self.plan_id, logical_key)
        if node_id in self.node_by_id:
            raise ChakraPlanError(f"duplicate plan-node key: {logical_key}")
        attrs: dict[str, Any] = {
            "artifact_kind": PLAN_KIND,
            "plan_id": self.plan_id,
            "plan_node_id": node_id,
            "event_kind": event_kind,
            "resource_id": resource_id,
            "candidate_id": self.candidate["candidate_id"],
            "mapping_id": self.candidate["mapping_id"],
            "semantic_op_id": self.candidate["semantic_op_id"],
            "model_revision_id": self.candidate["model_revision_id"],
            "layout_id": self.candidate["layout_id"],
            "kernel_id": self.candidate["kernel_id"],
            "hardware_profile_id": self.candidate["hardware_profile_id"],
            "calibration_revision": self.candidate["calibration_revision"],
            "timing_status": "plan_only_no_timing",
        }
        if buffer_id is not None:
            attrs["buffer_id"] = buffer_id
        if src_space is not None:
            attrs["src_space"] = src_space
        if dst_space is not None:
            attrs["dst_space"] = dst_space
        if byte_count is not None:
            attrs["bytes"] = byte_count
        if bytes_read is not None:
            attrs["bytes_read"] = bytes_read
        if bytes_written is not None:
            attrs["bytes_written"] = bytes_written
        attrs.update(extra_attrs or {})

        node = {
            "chakra_node_id": len(self.nodes) + 1,
            "name": name,
            "type": node_type,
            "event_kind": event_kind,
            "resource_id": resource_id,
            "plan_node_id": node_id,
            "logical_key": logical_key,
            "data_deps": sorted(set(data_deps or [])),
            "ctrl_deps": sorted(set(ctrl_deps or [])),
            "attributes": {f"tensor64.{key}": value for key, value in sorted(attrs.items())},
            "inputs": inputs or {"values": [], "shapes": [], "types": []},
            "outputs": outputs or {"values": [], "shapes": [], "types": []},
        }
        self.nodes.append(node)
        self.node_by_id[node_id] = node
        return node_id

    def build(self) -> dict[str, Any]:
        rows = self.contract["output_rows"]
        groups = self.contract["groups"]
        group_size = self.contract["group_size"]
        input_columns = self.contract["input_columns"]
        if rows % self.command_rows or self.command_rows % self.resident_rows:
            raise ChakraPlanError("candidate row commands do not evenly cover resident RSP chunks")
        if input_columns != groups * group_size:
            raise ChakraPlanError("projection group geometry disagrees with the logical input width")

        pi_tensor_id = _tensor_id(self.candidate["layout_id"], self.candidate["semantic_op_id"], "deployed-slab")
        pi_id = self.add_node(
            logical_key="pi/fetch-weight-slab",
            name="PI fetch Falcon gate projection slab",
            node_type="MEM_LOAD_NODE",
            event_kind="PI_SLAB_FETCH",
            resource_id="pi_dma",
            src_space="summercart64_rom",
            dst_space="rdram",
            buffer_id="falcon_gate_slab_rdram",
            byte_count=self.contract["slab_bytes"],
            inputs=_single_io(
                _tensor_id(self.candidate["layout_id"], self.candidate["semantic_op_id"], "cart-image-tensor"),
                [self.contract["slab_bytes"]],
                "bytes",
            ),
            outputs=_single_io(pi_tensor_id, [self.contract["slab_bytes"]], "bytes"),
            extra_attrs={
                "contention_group": self.rdram_contention_group,
                "work_boundary": "pi_dma_to_rdram",
                "rdram_mod_16": 0,
                "slab_count": self.contract["slab_count"],
                "slab_rows": self.contract["slab_rows"],
                "deployed_parameter_bytes": self.contract["deployed_parameter_bytes"],
            },
        )

        activation_fp32_id = _tensor_id(
            self.candidate["model_revision_id"], self.candidate["semantic_op_id"], "activation-fp32"
        )
        activation_q16_id = _tensor_id(
            self.candidate["model_revision_id"], self.candidate["semantic_op_id"], "activation-q16"
        )
        activation_sum_id = _tensor_id(
            self.candidate["model_revision_id"], self.candidate["semantic_op_id"], "activation-group-sums-i32"
        )
        quant_id = self.add_node(
            logical_key="cpu/activation-quantization",
            name="CPU dynamic activation quantization and group sums",
            node_type="COMP_NODE",
            event_kind="CPU_ACTIVATION_QUANTIZATION",
            resource_id="cpu",
            src_space="rdram",
            dst_space="rdram",
            bytes_read=input_columns * 4,
            bytes_written=(self.contract["activation_q16_bytes"] + self.contract["activation_group_sum_i32_bytes"]),
            inputs=_single_io(activation_fp32_id, [input_columns], "float32"),
            outputs={
                "values": [activation_q16_id, activation_sum_id],
                "shapes": [[input_columns], [groups]],
                "types": ["int16", "int32"],
            },
            extra_attrs={
                "contention_group": self.rdram_contention_group,
                "work_boundary": "cpu_quantize_and_group_sum",
                "activation_semantics": self.contract["semantic_quantization"]["activations"],
                "activation_q16_bytes": self.contract["activation_q16_bytes"],
                "activation_group_sum_i32_bytes": self.contract["activation_group_sum_i32_bytes"],
            },
        )

        group_dot_aggregate_id = _tensor_id(
            self.candidate["model_revision_id"], self.candidate["semantic_op_id"], "all-group-dots-i32"
        )
        for group in range(groups):
            activation_group_id = _tensor_id(activation_q16_id, "group", group)
            for row_base in range(0, rows, self.command_rows):
                command_index = group * (rows // self.command_rows) + row_base // self.command_rows
                command_key = f"command/g{group}/r{row_base}"
                command_last_output: str | None = None

                activation_dma_id = self.add_node(
                    logical_key=f"{command_key}/activation-dma",
                    name=f"SP DMA activation group {group} for rows {row_base}:{row_base + self.command_rows}",
                    node_type="MEM_LOAD_NODE",
                    event_kind="SP_DMA_ACTIVATION_TO_DMEM",
                    resource_id="sp_dma",
                    data_deps=[quant_id],
                    ctrl_deps=[
                        dep
                        for dep in (self.last_sp_dma, self.previous_command_last_output)
                        if dep is not None
                    ],
                    buffer_id="rsp_dmem.activation0",
                    src_space="rdram",
                    dst_space="rsp_dmem",
                    byte_count=self.activation_buffer_bytes,
                    inputs=_single_io(activation_group_id, [group_size], "int16"),
                    outputs=_single_io(activation_group_id, [group_size], "int16"),
                    extra_attrs={
                        "contention_group": self.rdram_contention_group,
                        "work_boundary": "sp_dma_transfer",
                        "rdram_mod_16": 0,
                        "rsp_dmem_mod_16": 0,
                        "group_index": group,
                        "command_index": command_index,
                        "command_rows": self.command_rows,
                        "row_base": row_base,
                    },
                )
                self.dma_totals["activation"] += self.activation_buffer_bytes
                self.last_sp_dma = activation_dma_id

                row_chunks = self.chunks_per_command
                weight_dma_ids: list[str] = []
                rsp_compute_ids: list[str] = []
                output_dma_ids: list[str] = []

                first_row = row_base
                first_weight_id = _tensor_id(
                    self.candidate["layout_id"], self.candidate["semantic_op_id"], "weight-code-tile",
                    group, first_row, first_row + self.resident_rows,
                )
                first_weight_dma = self.add_node(
                    logical_key=f"{command_key}/weight-dma/0",
                    name=f"SP DMA weight group {group} rows {first_row}:{first_row + self.resident_rows}",
                    node_type="MEM_LOAD_NODE",
                    event_kind="SP_DMA_WEIGHT_TO_DMEM",
                    resource_id="sp_dma",
                    data_deps=[pi_id],
                    ctrl_deps=[activation_dma_id],
                    buffer_id="rsp_dmem.weight0",
                    src_space="rdram",
                    dst_space="rsp_dmem",
                    byte_count=self.weight_buffer_bytes,
                    inputs=_single_io(first_weight_id, [self.resident_rows, group_size], "uint4_group_affine"),
                    outputs=_single_io(first_weight_id, [self.resident_rows, group_size], "uint4_group_affine"),
                    extra_attrs={
                        "contention_group": self.rdram_contention_group,
                        "work_boundary": "sp_dma_transfer",
                        "rdram_mod_16": 0,
                        "rsp_dmem_mod_16": 0,
                        "group_index": group,
                        "command_index": command_index,
                        "resident_chunk_index": 0,
                        "row_base": first_row,
                        "row_count": self.resident_rows,
                    },
                )
                weight_dma_ids.append(first_weight_dma)
                self.dma_totals["weight"] += self.weight_buffer_bytes
                self.last_sp_dma = first_weight_dma

                for chunk_index in range(row_chunks):
                    row_start = row_base + chunk_index * self.resident_rows
                    if chunk_index + 1 < row_chunks:
                        next_row = row_start + self.resident_rows
                        next_weight_id = _tensor_id(
                            self.candidate["layout_id"], self.candidate["semantic_op_id"], "weight-code-tile",
                            group, next_row, next_row + self.resident_rows,
                        )
                        next_weight_dma = self.add_node(
                            logical_key=f"{command_key}/weight-dma/{chunk_index + 1}",
                            name=f"SP DMA weight group {group} rows {next_row}:{next_row + self.resident_rows}",
                            node_type="MEM_LOAD_NODE",
                            event_kind="SP_DMA_WEIGHT_TO_DMEM",
                            resource_id="sp_dma",
                            data_deps=[pi_id],
                            ctrl_deps=[self.last_sp_dma] if self.last_sp_dma else [],
                            buffer_id=f"rsp_dmem.weight{(chunk_index + 1) % self.weight_buffer_count}",
                            src_space="rdram",
                            dst_space="rsp_dmem",
                            byte_count=self.weight_buffer_bytes,
                            inputs=_single_io(next_weight_id, [self.resident_rows, group_size], "uint4_group_affine"),
                            outputs=_single_io(next_weight_id, [self.resident_rows, group_size], "uint4_group_affine"),
                            extra_attrs={
                                "contention_group": self.rdram_contention_group,
                                "work_boundary": "sp_dma_transfer",
                                "rdram_mod_16": 0,
                                "rsp_dmem_mod_16": 0,
                                "group_index": group,
                                "command_index": command_index,
                                "resident_chunk_index": chunk_index + 1,
                                "row_base": next_row,
                                "row_count": self.resident_rows,
                            },
                        )
                        weight_dma_ids.append(next_weight_dma)
                        self.dma_totals["weight"] += self.weight_buffer_bytes
                        self.last_sp_dma = next_weight_dma

                    dot_tensor_id = _tensor_id(
                        self.candidate["model_revision_id"], self.candidate["semantic_op_id"],
                        "group-dot-i32-tile", group, row_start, row_start + self.resident_rows,
                    )
                    compute_ctrl_deps = [command_last_output] if command_last_output else []
                    compute_id = self.add_node(
                        logical_key=f"{command_key}/rsp-compute/{chunk_index}",
                        name=f"RSP int4 group dot group {group} rows {row_start}:{row_start + self.resident_rows}",
                        node_type="COMP_NODE",
                        event_kind="RSP_GEMV_CHUNK",
                        resource_id="rsp",
                        data_deps=[activation_dma_id, weight_dma_ids[chunk_index]],
                        ctrl_deps=compute_ctrl_deps,
                        src_space="rsp_dmem",
                        dst_space="rsp_dmem",
                        inputs={
                            "values": [activation_group_id, self.node_by_id[weight_dma_ids[chunk_index]]["outputs"]["values"][0]],
                            "shapes": [[group_size], [self.resident_rows, group_size]],
                            "types": ["int16", "uint4_group_affine"],
                        },
                        outputs=_single_io(dot_tensor_id, [self.resident_rows], "int32"),
                        extra_attrs={
                            "work_boundary": "rsp_vector_dot_compute_only",
                            "group_index": group,
                            "command_index": command_index,
                            "command_rows": self.command_rows,
                            "resident_chunk_index": chunk_index,
                            "row_base": row_start,
                            "row_count": self.resident_rows,
                            "mac_count": self.resident_rows * group_size,
                            "weight_prefetch_buffer_count": 2,
                            "weight_prefetch_next_chunk": chunk_index + 1 < row_chunks,
                        },
                    )
                    rsp_compute_ids.append(compute_id)
                    self.all_rsp_compute_ids.append(compute_id)
                    self.compute_mac_count += self.resident_rows * group_size

                    output_dma_ctrl = [self.last_sp_dma] if self.last_sp_dma else []
                    output_dma_id = self.add_node(
                        logical_key=f"{command_key}/output-dma/{chunk_index}",
                        name=f"SP DMA group dot group {group} rows {row_start}:{row_start + self.resident_rows} to RDRAM",
                        node_type="MEM_STORE_NODE",
                        event_kind="SP_DMA_GROUP_DOT_TO_RDRAM",
                        resource_id="sp_dma",
                        data_deps=[compute_id],
                        ctrl_deps=output_dma_ctrl,
                        buffer_id="rsp_dmem.output0",
                        src_space="rsp_dmem",
                        dst_space="rdram",
                        byte_count=self.output_buffer_bytes,
                        inputs=_single_io(dot_tensor_id, [self.resident_rows], "int32"),
                        outputs=_single_io(dot_tensor_id, [self.resident_rows], "int32"),
                        extra_attrs={
                            "contention_group": self.rdram_contention_group,
                            "work_boundary": "sp_dma_transfer",
                            "rdram_mod_16": 0,
                            "rsp_dmem_mod_16": 0,
                            "group_index": group,
                            "command_index": command_index,
                            "resident_chunk_index": chunk_index,
                            "row_base": row_start,
                            "row_count": self.resident_rows,
                        },
                    )
                    output_dma_ids.append(output_dma_id)
                    self.all_output_dma_ids.append(output_dma_id)
                    self.output_tensor_ids.append(dot_tensor_id)
                    self.dma_totals["output"] += self.output_buffer_bytes
                    command_last_output = output_dma_id
                    self.last_sp_dma = output_dma_id

                self.previous_command_last_output = command_last_output

        if len(self.all_output_dma_ids) != self.command_count * self.chunks_per_command:
            raise ChakraPlanError("materialized command/chunk count disagrees with mapping accounting")
        wait_id = self.add_node(
            logical_key="cpu/rspq-wait-cache-invalidate",
            name="CPU wait for RSP queue and invalidate group-dot output",
            node_type="COMP_NODE",
            event_kind="CPU_RSP_WAIT_AND_INVALIDATE",
            resource_id="cpu",
            data_deps=self.all_output_dma_ids,
            src_space="rdram_uncached_alias",
            dst_space="cpu_cache",
            byte_count=self.contract["group_dot_bytes"],
            inputs=_single_io(group_dot_aggregate_id, [groups, rows], "int32"),
            outputs=_single_io(group_dot_aggregate_id, [groups, rows], "int32"),
            extra_attrs={
                "contention_group": self.rdram_contention_group,
                "work_boundary": "drained_rsp_wait_plus_invalidate",
                "rsp_command_count": self.command_count,
                "completion_barrier": True,
            },
        )

        metadata_id = _tensor_id(self.candidate["layout_id"], self.candidate["semantic_op_id"], "bf16-scale-bias")
        output_fp32_id = _tensor_id(
            self.candidate["model_revision_id"], self.candidate["semantic_op_id"], "output-fp32"
        )
        epilogue_read_bytes = (
            self.contract["group_dot_bytes"]
            + self.contract["weight_metadata_bytes"]
            + self.contract["activation_group_sum_i32_bytes"]
        )
        epilogue_id = self.add_node(
            logical_key="cpu/affine-epilogue",
            name="CPU BF16 group affine epilogue and final output",
            node_type="COMP_NODE",
            event_kind="CPU_AFFINE_EPILOGUE",
            resource_id="cpu",
            data_deps=[pi_id, quant_id, wait_id],
            src_space="rdram",
            dst_space="rdram",
            bytes_read=epilogue_read_bytes,
            bytes_written=self.contract["final_output_fp32_bytes"],
            inputs={
                "values": [group_dot_aggregate_id, metadata_id, activation_sum_id],
                "shapes": [[groups, rows], [groups, rows], [groups]],
                "types": ["int32", "bf16_scale_bias", "int32"],
            },
            outputs=_single_io(output_fp32_id, [rows], "float32"),
            extra_attrs={
                "contention_group": self.rdram_contention_group,
                "work_boundary": "cpu_affine_epilogue",
                "metadata_semantics": self.contract["semantic_quantization"]["weights"],
                "epilogue_semantics": self.contract["semantic_quantization"]["epilogue"],
            },
        )

        expected_dma = self.candidate["accounting"]
        if (
            self.dma_totals["weight"] != expected_dma["sp_dma_to_dmem_weight_bytes"]
            or self.dma_totals["activation"] != expected_dma["sp_dma_to_dmem_activation_bytes"]
            or self.dma_totals["output"] != expected_dma["sp_dma_from_dmem_group_dot_bytes"]
            or self.compute_mac_count != self.contract["mac_count"]
        ):
            raise ChakraPlanError("materialized event bytes/operations disagree with the independent mapping ledger")

        plan = {
            "artifact_kind": PLAN_KIND,
            "plan_schema_version": PLAN_SCHEMA_VERSION,
            "plan_id": self.plan_id,
            "status": "complete_dependency_resource_plan_no_timing",
            "timing": {
                "status": "not_present",
                "authoritative": False,
                "reason": "Chakra plan stores dependencies; Tensor64 calibration and physical observations are separate artifacts.",
            },
            "lineage": {
                "model_id": self.workload["model_id"],
                "model_revision_id": self.candidate["model_revision_id"],
                "semantic_op_id": self.candidate["semantic_op_id"],
                "layout_id": self.candidate["layout_id"],
                "tensor_id": self.workload["tensor_id"],
                "candidate_id": self.candidate["candidate_id"],
                "mapping_id": self.candidate["mapping_id"],
                "kernel_id": self.candidate["kernel_id"],
                "hardware_profile_id": self.candidate["hardware_profile_id"],
                "profile_binding_status": self.manifest["hardware"]["profile_status"],
                "calibration_revision": self.candidate["calibration_revision"],
            },
            "mapping_status": {
                "candidate_status": self.candidate["status"],
                "timeloop_search_executed": bool(self.manifest["validation"]["timeloop_search_executed"]),
                "physical_timing_predicted": False,
            },
            "workload": {
                "operator": self.workload["operator"],
                "input_shape": self.workload["input_shape"],
                "output_shape": self.workload["output_shape"],
                "weight_shape": self.workload["weight_shape"],
                "group_size": group_size,
                "groups": groups,
                "command_rows": self.command_rows,
            },
            "resources": {
                "contention_groups": self.hardware["contention_groups"],
                "rsp_dmem": {
                    "kernel_allocation_bytes": self.hardware["rsp_dmem_allocation_bytes"],
                    "capacity_bytes": self.hardware["rsp_dmem_capacity_bytes"],
                    "slack_bytes": self.hardware["rsp_dmem_capacity_bytes"] - self.hardware["rsp_dmem_allocation_bytes"],
                    "active_single_vector_buffers": {
                        "activation": self.activation_buffer_bytes,
                        "weight_ping_pong": [self.weight_buffer_bytes] * self.weight_buffer_count,
                        "group_dot_output": self.output_buffer_bytes,
                    },
                    "kernel_scratch_buffers": {
                        "activation": {
                            "count": self.kernel["activation_buffer_count"],
                            "bytes_each": self.activation_buffer_bytes,
                        },
                        "weight": {
                            "count": self.weight_buffer_count,
                            "bytes_each": self.weight_buffer_bytes,
                        },
                        "group_dot_output": {
                            "count": self.kernel["output_buffer_count"],
                            "bytes_each": self.output_buffer_bytes,
                        },
                        "resident_rows_per_weight_chunk": self.resident_rows,
                    },
                },
                "rdram": {
                    "capacity_bytes": self.hardware["rdram_capacity_bytes"],
                    "projection_working_set_bytes": self.hardware["rdram_projection_working_set_bytes"],
                },
            },
            "accounting": {
                "pi_slab_bytes": self.contract["slab_bytes"],
                "sp_dma_weight_bytes": self.dma_totals["weight"],
                "sp_dma_activation_bytes": self.dma_totals["activation"],
                "sp_dma_group_dot_bytes": self.dma_totals["output"],
                "rsp_command_count": self.command_count,
                "rsp_resident_chunk_count": len(self.all_rsp_compute_ids),
                "rsp_mac_count": self.compute_mac_count,
                "cpu_epilogue_read_bytes": epilogue_read_bytes,
                "cpu_epilogue_write_bytes": self.contract["final_output_fp32_bytes"],
            },
            "nodes": self.nodes,
            "terminal_node_id": epilogue_id,
        }
        validate_chakra_plan(plan)
        return plan


def build_chakra_plan(manifest: dict[str, Any], candidate_id: str) -> dict[str, Any]:
    """Build and validate one candidate's Chakra plan JSON document."""
    matches = [item for item in manifest.get("candidates", []) if item.get("candidate_id") == candidate_id]
    if len(matches) != 1:
        raise ChakraPlanError(f"expected one candidate {candidate_id!r}, found {len(matches)}")
    return _PlanBuilder(manifest, matches[0]).build()


def validate_chakra_plan(plan: dict[str, Any]) -> None:
    """Validate IDs, dependency/resource edges, byte totals, and no-timing invariant."""
    if plan.get("artifact_kind") != PLAN_KIND or plan.get("plan_schema_version") != PLAN_SCHEMA_VERSION:
        raise ChakraPlanError("unsupported Tensor64 Chakra plan kind or version")
    if plan.get("timing", {}).get("status") != "not_present" or plan["timing"].get("authoritative") is not False:
        raise ChakraPlanError("canonical plan must not contain authoritative timing")
    lineage = plan.get("lineage")
    if not isinstance(lineage, dict):
        raise ChakraPlanError("plan lineage is missing")
    stable_lineage_fields = (
        "candidate_id",
        "mapping_id",
        "semantic_op_id",
        "model_revision_id",
        "layout_id",
        "kernel_id",
        "hardware_profile_id",
        "calibration_revision",
    )
    if any(not isinstance(lineage.get(key), str) or not lineage[key] for key in stable_lineage_fields):
        raise ChakraPlanError("plan lineage is missing a stable identity")
    if not isinstance(lineage.get("profile_binding_status"), str) or not lineage["profile_binding_status"]:
        raise ChakraPlanError("plan lineage is missing hardware profile binding status")
    expected_plan_id = stable_id("plan", lineage["candidate_id"], PLAN_SCHEMA_VERSION)
    if plan.get("plan_id") != expected_plan_id:
        raise ChakraPlanError("plan_id is not deterministic for its candidate and schema")
    nodes = plan.get("nodes")
    if not isinstance(nodes, list) or not nodes:
        raise ChakraPlanError("plan has no nodes")
    node_ids = [node.get("plan_node_id") for node in nodes]
    if len(set(node_ids)) != len(node_ids) or any(not isinstance(value, str) for value in node_ids):
        raise ChakraPlanError("plan_node_id values are missing or duplicated")
    logical_keys = [node.get("logical_key") for node in nodes]
    if any(not isinstance(value, str) or not value for value in logical_keys) or len(set(logical_keys)) != len(logical_keys):
        raise ChakraPlanError("plan node logical keys are missing or duplicated")
    node_map = {node["plan_node_id"]: node for node in nodes}
    contention_groups = plan.get("resources", {}).get("contention_groups")
    if not isinstance(contention_groups, list):
        raise ChakraPlanError("plan is missing resource-owned contention groups")
    contention_by_id = {
        group.get("id"): group
        for group in contention_groups
        if isinstance(group, dict) and isinstance(group.get("id"), str)
    }
    if len(contention_by_id) != len(contention_groups):
        raise ChakraPlanError("plan contention group IDs are missing or duplicated")
    chakra_ids = [node.get("chakra_node_id") for node in nodes]
    if chakra_ids != list(range(1, len(nodes) + 1)):
        raise ChakraPlanError("Chakra node IDs must be deterministic and contiguous from one")

    indegree: dict[str, int] = {node_id: 0 for node_id in node_ids}
    children: dict[str, list[str]] = defaultdict(list)
    for node in nodes:
        expected_node_id = stable_id("plan_node", plan["plan_id"], node["logical_key"])
        if node["plan_node_id"] != expected_node_id:
            raise ChakraPlanError(f"plan_node_id is not deterministic for {node['logical_key']}")
        if node.get("resource_id") not in RESOURCE_IDS:
            raise ChakraPlanError(f"node uses unknown resource: {node.get('resource_id')}")
        if node.get("type") not in CHAKRA_TYPES:
            raise ChakraPlanError(f"node uses unsupported Chakra type: {node.get('type')}")
        if "start_time_micros" in node or "duration_micros" in node or "predicted_duration" in node:
            raise ChakraPlanError("canonical plan nodes must not contain timing values")
        attrs = node.get("attributes", {})
        if attrs.get("tensor64.timing_status") != "plan_only_no_timing":
            raise ChakraPlanError("node timing status is missing or invalid")
        contention_group_id = attrs.get("tensor64.contention_group")
        if contention_group_id is not None:
            contention_group = contention_by_id.get(contention_group_id)
            if not isinstance(contention_group, dict):
                raise ChakraPlanError(
                    f"node references unknown resource-owned contention group {contention_group_id!r}"
                )
            if node["resource_id"] not in contention_group.get("resources", []):
                raise ChakraPlanError(
                    f"contention group {contention_group_id!r} does not own resource {node['resource_id']!r}"
                )
        if any(attrs.get(f"tensor64.{key}") != lineage[key] for key in stable_lineage_fields):
            raise ChakraPlanError(f"node lineage disagrees with plan lineage for {node['logical_key']}")
        for dep_type in ("data_deps", "ctrl_deps"):
            deps = node.get(dep_type, [])
            if len(set(deps)) != len(deps):
                raise ChakraPlanError(f"duplicate {dep_type} on {node['plan_node_id']}")
            for dep in deps:
                if dep not in node_map or dep == node["plan_node_id"]:
                    raise ChakraPlanError(f"invalid {dep_type} edge {dep!r} on {node['plan_node_id']}")
                indegree[node["plan_node_id"]] += 1
                children[dep].append(node["plan_node_id"])

    ready = deque(node_id for node_id in node_ids if indegree[node_id] == 0)
    visited = 0
    while ready:
        current = ready.popleft()
        visited += 1
        for child in children[current]:
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(child)
    if visited != len(nodes):
        raise ChakraPlanError("plan dependencies contain a cycle")

    event_counts: dict[str, int] = defaultdict(int)
    for node in nodes:
        event_counts[node["event_kind"]] += 1
    accounting = plan["accounting"]
    if event_counts["PI_SLAB_FETCH"] != 1 or event_counts["CPU_ACTIVATION_QUANTIZATION"] != 1:
        raise ChakraPlanError("plan must contain one PI fetch and one activation quantization node")
    if event_counts["SP_DMA_ACTIVATION_TO_DMEM"] != accounting["rsp_command_count"]:
        raise ChakraPlanError("activation DMA nodes do not match RSP command count")
    if event_counts["RSP_GEMV_CHUNK"] != accounting["rsp_resident_chunk_count"]:
        raise ChakraPlanError("RSP compute node count disagrees with the resident chunk count")
    if event_counts["SP_DMA_WEIGHT_TO_DMEM"] != accounting["rsp_resident_chunk_count"]:
        raise ChakraPlanError("weight DMA node count disagrees with the resident chunk count")
    if event_counts["SP_DMA_GROUP_DOT_TO_RDRAM"] != accounting["rsp_resident_chunk_count"]:
        raise ChakraPlanError("group-dot DMA node count disagrees with the resident chunk count")
    if event_counts["CPU_RSP_WAIT_AND_INVALIDATE"] != 1 or event_counts["CPU_AFFINE_EPILOGUE"] != 1:
        raise ChakraPlanError("plan must contain one RSP completion and one CPU epilogue node")

    workload = plan.get("workload", {})
    dmem = plan.get("resources", {}).get("rsp_dmem", {})
    scratch = dmem.get("kernel_scratch_buffers", {})
    try:
        input_shape = workload["input_shape"]
        output_shape = workload["output_shape"]
        groups = workload["groups"]
        group_size = workload["group_size"]
        command_rows = workload["command_rows"]
        resident_rows = scratch["resident_rows_per_weight_chunk"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ChakraPlanError("workload or kernel geometry is incomplete") from exc
    if (
        not isinstance(input_shape, list)
        or len(input_shape) != 2
        or input_shape[0] != 1
        or not isinstance(output_shape, list)
        or len(output_shape) != 2
        or output_shape[0] != 1
    ):
        raise ChakraPlanError("current projection plan supports exact single-vector matrix shapes")
    rows = output_shape[1]
    dimensions = (rows, groups, group_size, command_rows, resident_rows)
    if any(not isinstance(value, int) or isinstance(value, bool) or value <= 0 for value in dimensions):
        raise ChakraPlanError("workload and kernel geometry dimensions must be positive integers")
    if (
        input_shape[1] != groups * group_size
        or rows % command_rows
        or command_rows % resident_rows
        or group_size % 2
    ):
        raise ChakraPlanError("command and resident chunk geometry does not exactly cover the workload")
    expected_commands = groups * (rows // command_rows)
    expected_chunks = expected_commands * (command_rows // resident_rows)
    if accounting["rsp_command_count"] != expected_commands:
        raise ChakraPlanError("RSP command count does not cover the mapped workload")
    if accounting["rsp_resident_chunk_count"] != expected_chunks:
        raise ChakraPlanError("resident chunk count does not cover the mapped workload")
    expected_traffic = {
        "activation": expected_commands * group_size * 2,
        "weight": rows * groups * group_size // 2,
        "output": rows * groups * 4,
        "macs": rows * groups * group_size,
    }
    if any(accounting[key] != expected for key, expected in (
        ("sp_dma_activation_bytes", expected_traffic["activation"]),
        ("sp_dma_weight_bytes", expected_traffic["weight"]),
        ("sp_dma_group_dot_bytes", expected_traffic["output"]),
        ("rsp_mac_count", expected_traffic["macs"]),
    )):
        raise ChakraPlanError("workload-level byte or operation accounting is incomplete")

    sums = defaultdict(int)
    for node in nodes:
        attrs = node["attributes"]
        if node["event_kind"] == "PI_SLAB_FETCH":
            sums["pi"] += attrs.get("tensor64.bytes", 0)
        elif node["event_kind"] == "SP_DMA_ACTIVATION_TO_DMEM":
            sums["activation"] += attrs.get("tensor64.bytes", 0)
        elif node["event_kind"] == "SP_DMA_WEIGHT_TO_DMEM":
            sums["weight"] += attrs.get("tensor64.bytes", 0)
        elif node["event_kind"] == "SP_DMA_GROUP_DOT_TO_RDRAM":
            sums["output"] += attrs.get("tensor64.bytes", 0)
        elif node["event_kind"] == "RSP_GEMV_CHUNK":
            sums["macs"] += attrs.get("tensor64.mac_count", 0)
    for name, expected in (
        ("pi", accounting["pi_slab_bytes"]),
        ("activation", accounting["sp_dma_activation_bytes"]),
        ("weight", accounting["sp_dma_weight_bytes"]),
        ("output", accounting["sp_dma_group_dot_bytes"]),
        ("macs", accounting["rsp_mac_count"]),
    ):
        if sums[name] != expected:
            raise ChakraPlanError(f"{name} event accounting {sums[name]} != expected {expected}")

    dmem = plan["resources"]["rsp_dmem"]
    rdram = plan["resources"]["rdram"]
    if dmem["kernel_allocation_bytes"] > dmem["capacity_bytes"]:
        raise ChakraPlanError("plan exceeds RSP DMEM capacity")
    if rdram["projection_working_set_bytes"] > rdram["capacity_bytes"]:
        raise ChakraPlanError("plan exceeds RDRAM capacity")
    terminal_id = plan.get("terminal_node_id")
    if terminal_id not in node_map or node_map[terminal_id].get("event_kind") != "CPU_AFFINE_EPILOGUE":
        raise ChakraPlanError("terminal plan node is missing or is not the CPU epilogue")


def _write_delimited(stream: BinaryIO, message: Any) -> None:
    payload = message.SerializeToString(deterministic=True)
    length = len(payload)
    while length > 0x7F:
        stream.write(bytes([(length & 0x7F) | 0x80]))
        length >>= 7
    stream.write(bytes([length]))
    stream.write(payload)


def write_chakra_protobuf(plan: dict[str, Any], path: str | Path) -> None:
    """Write Chakra's length-delimited GlobalMetadata and Node records."""
    validate_chakra_plan(plan)
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lineage = plan["lineage"]
    metadata = GlobalMetadata(version=CHAKRA_PACKAGE_VERSION)
    metadata_attrs: dict[str, Any] = {
        "artifact_kind": "EXECUTION_PLAN",
        "plan_schema_version": PLAN_SCHEMA_VERSION,
        "plan_id": plan["plan_id"],
        "timing_status": "not_present",
        "timeloop_search_executed": plan["mapping_status"]["timeloop_search_executed"],
    }
    metadata_attrs.update(lineage)
    for key, value in sorted(metadata_attrs.items()):
        metadata.attr.add().CopyFrom(_attribute(f"tensor64.{key}", value))

    node_ids = {node["plan_node_id"]: node["chakra_node_id"] for node in plan["nodes"]}
    with output_path.open("wb") as stream:
        _write_delimited(stream, metadata)
        for item in plan["nodes"]:
            chakra_node = Node(
                id=item["chakra_node_id"],
                name=item["name"],
                type=CHAKRA_TYPES[item["type"]],
            )
            chakra_node.ctrl_deps.extend(node_ids[dep] for dep in item["ctrl_deps"])
            chakra_node.data_deps.extend(node_ids[dep] for dep in item["data_deps"])
            for attr_name, value in sorted(item["attributes"].items()):
                chakra_node.attr.add().CopyFrom(_attribute(attr_name, value))
            for field in ("inputs", "outputs"):
                io = getattr(chakra_node, field)
                io.values = _canonical_json(item[field]["values"])
                io.shapes = _canonical_json(item[field]["shapes"])
                io.types = _canonical_json(item[field]["types"])
            _write_delimited(stream, chakra_node)


def _human_readable(plan: dict[str, Any]) -> str:
    lines = [
        f"artifact_kind: {plan['artifact_kind']}",
        f"plan_id: {plan['plan_id']}",
        f"candidate_id: {plan['lineage']['candidate_id']}",
        f"mapping_id: {plan['lineage']['mapping_id']}",
        "timing: absent (plan-only artifact)",
        f"nodes: {len(plan['nodes'])}",
        "",
    ]
    for node in plan["nodes"]:
        attrs = node["attributes"]
        dep_ids = node["data_deps"] + node["ctrl_deps"]
        dep_suffix = ",".join(dep_ids) if dep_ids else "-"
        byte_count = attrs.get("tensor64.bytes")
        byte_suffix = f" bytes={byte_count}" if byte_count is not None else ""
        lines.append(
            f"{node['chakra_node_id']:04d} {node['event_kind']} resource={node['resource_id']}"
            f"{byte_suffix} plan_node_id={node['plan_node_id']} deps={dep_suffix}"
        )
    return "\n".join(lines) + "\n"


def write_chakra_plans(
    *,
    mapping_bundle_dir: str | Path,
    output_dir: str | Path,
    candidate_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Emit plan JSON, Chakra protobuf, and readable text for selected candidates."""
    bundle_dir = Path(mapping_bundle_dir)
    manifest = load_json(bundle_dir / "manifest.json")
    selected = candidate_ids or [item["candidate_id"] for item in manifest.get("candidates", [])]
    if not selected:
        raise ChakraPlanError("mapping bundle has no candidate mappings")
    if len(set(selected)) != len(selected):
        raise ChakraPlanError("candidate selection contains duplicates")

    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    exports = []
    for candidate_id in selected:
        plan = build_chakra_plan(manifest, candidate_id)
        candidate_dir = root / candidate_id
        candidate_dir.mkdir(parents=True, exist_ok=True)
        (candidate_dir / "plan.json").write_text(
            json.dumps(plan, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        write_chakra_protobuf(plan, candidate_dir / "plan.chakra.et")
        (candidate_dir / "plan.txt").write_text(_human_readable(plan), encoding="utf-8")
        exports.append(
            {
                "candidate_id": candidate_id,
                "mapping_id": plan["lineage"]["mapping_id"],
                "plan_id": plan["plan_id"],
                "status": plan["status"],
                "node_count": len(plan["nodes"]),
                "files": {
                    "plan_json": f"{candidate_id}/plan.json",
                    "chakra_protobuf": f"{candidate_id}/plan.chakra.et",
                    "human_readable": f"{candidate_id}/plan.txt",
                },
            }
        )
    result = {
        "artifact_kind": "tensor64_chakra_plan_bundle",
        "plan_schema_version": PLAN_SCHEMA_VERSION,
        "chakra_package_version": CHAKRA_PACKAGE_VERSION,
        "chakra_schema_source_revision": CHAKRA_SOURCE_REVISION,
        "timing_status": "not_present",
        "plans": exports,
    }
    (root / "manifest.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mapping-bundle", required=True, help="Timeloop adapter bundle directory")
    parser.add_argument("--output-dir", required=True, help="directory for Chakra plan artifacts")
    parser.add_argument("--candidate-id", action="append", help="candidate ID to emit; repeat to select several")
    args = parser.parse_args(argv)
    result = write_chakra_plans(
        mapping_bundle_dir=args.mapping_bundle,
        output_dir=args.output_dir,
        candidate_ids=args.candidate_id,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
