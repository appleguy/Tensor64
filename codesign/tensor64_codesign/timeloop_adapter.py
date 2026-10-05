"""Generate Timeloop v4 mapping inputs for the deployed Falcon projection.

Timeloop models the packed INT4-by-INT16 group contraction. Tensor64 retains
ownership of T64F packing, exact byte accounting, N64 resources, timing, and the
CPU affine epilogue. Timeloop output is mapping evidence only; it is not a
physical N64 timing oracle.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path
from typing import Any

from .ids import stable_id
from .manifests import load_json, validate_resource_manifest
from .onnx_projection import (
    PROJECTION_TENSOR,
    inspect_projection_artifacts,
    write_layout_overlay,
    write_projection_model,
)
from .t64f import find_tensor


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROFILE = REPO_ROOT / "codesign/configs/hardware/physical-safe-template.json"
DEFAULT_KERNEL = REPO_ROOT / "benchmarks/n64/rsp/rsp_gemv_i4v.S"
DEFAULT_COMMAND_ROWS = (32, 64, 128, 256)
TIMELOOP_VERSION = 0.4


class TimeloopAdapterError(ValueError):
    """Raised when the ONNX/layout/resource evidence cannot be mapped safely."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _macro_offset(source: str, name: str) -> int:
    match = re.search(
        rf"^#define\s+{re.escape(name)}\s+\(%lo\(GV_STATE\)\s*\+\s*(0x[0-9A-Fa-f]+)\)",
        source,
        re.MULTILINE,
    )
    if not match:
        raise TimeloopAdapterError(f"RSP source is missing DMEM symbol {name}")
    return int(match.group(1), 16)


def inspect_rsp_kernel(kernel_path: str | Path = DEFAULT_KERNEL) -> dict[str, Any]:
    """Read default-off vector-kernel scratch geometry from checked-in source."""
    path = Path(kernel_path).resolve()
    source = path.read_text(encoding="utf-8")
    state_sizes = re.findall(
        r"GV_STATE:\s*\.ds\.b\s+(0x[0-9A-Fa-f]+)", source
    )
    if len(state_sizes) < 2:
        raise TimeloopAdapterError("cannot find both RSP epilogue DMEM variants")
    # The checked-in source's second branch is the default-off RSP epilogue.
    state_bytes = int(state_sizes[-1], 16)
    if state_bytes != 0xA00:
        raise TimeloopAdapterError(
            "unexpected default RSP state size; review the kernel manifest"
        )

    constants = re.search(
        r"GV_CONST_DATA:\s*((?:\s*\.half[^\n]*\n)+)", source
    )
    if not constants:
        raise TimeloopAdapterError("cannot identify default RSP vector constants")
    constant_halfwords = sum(
        len(line.split(","))
        for line in constants.group(1).splitlines()
        if line.strip().startswith(".half")
    )
    constant_bytes = constant_halfwords * 2

    activation_buffer_bytes = _macro_offset(source, "GV_ACT1") - _macro_offset(
        source, "GV_ACT0"
    )
    weight_buffer_bytes = _macro_offset(source, "GV_W1") - _macro_offset(
        source, "GV_W0"
    )
    output_buffer_bytes = _macro_offset(source, "GV_OUT1") - _macro_offset(
        source, "GV_OUT0"
    )
    if (activation_buffer_bytes, weight_buffer_bytes, output_buffer_bytes) != (
        128,
        1024,
        128,
    ):
        raise TimeloopAdapterError(
            "RSP scratch buffers differ from the audited activation/weight/output geometry"
        )
    if "srl  s6, a3, 5" not in source or "li   t6, 4" not in source:
        raise TimeloopAdapterError("RSP source no longer processes 32-row chunks")
    if constant_bytes != 64:
        raise TimeloopAdapterError(
            f"expected 64 bytes of default vector constants, found {constant_bytes}"
        )

    allocated_state_bytes = 2 * (
        activation_buffer_bytes + weight_buffer_bytes + output_buffer_bytes
    )
    if allocated_state_bytes != state_bytes:
        raise TimeloopAdapterError(
            f"RSP buffer geometry {allocated_state_bytes} does not match "
            f"reserved state {state_bytes}"
        )
    source_key = (
        path.relative_to(REPO_ROOT).as_posix()
        if path.is_relative_to(REPO_ROOT)
        else f"external/{path.name}"
    )
    source_hash = _sha256(path)
    return {
        "kernel_source": source_key,
        "kernel_source_sha256": source_hash,
        "kernel_id": stable_id(
            "kernel",
            "rsp_gemv_i4v",
            source_hash,
            "rsp_gemv_i4v;group_size=64;rows_in_simd_lanes;default_epilogue_off",
        ),
        "rows_per_weight_chunk": 32,
        "simd_lanes": 8,
        "weight_buffer_count": 2,
        "weight_buffer_bytes_each": weight_buffer_bytes,
        "activation_buffer_count": 2,
        "activation_buffer_bytes_each": activation_buffer_bytes,
        "output_buffer_count": 2,
        "output_buffer_bytes_each": output_buffer_bytes,
        "reserved_state_bytes": state_bytes,
        "vector_constant_bytes": constant_bytes,
        "rsp_dmem_allocation_bytes": state_bytes + constant_bytes,
        "rsp_imem_linked_bytes": None,
        "rsp_imem_check": "requires linked RSP ELF measurement",
    }


def _projection_problem(contract: dict[str, Any]) -> dict[str, Any]:
    return {
        "problem": {
            "version": TIMELOOP_VERSION,
            "shape": {
                "name": "Tensor64_Falcon_GateProjection_GroupDot",
                "dimensions": ["O", "G", "P", "L"],
                "data_spaces": [
                    {
                        "name": "WeightWordsU16",
                        "projection": [["O"], ["G"], ["P"]],
                    },
                    {
                        "name": "ActivationQ16",
                        "projection": [["G"], ["P"], ["L"]],
                    },
                    {
                        "name": "GroupDotLo16",
                        "projection": [["O"], ["G"]],
                        "read-write": True,
                    },
                    {
                        "name": "GroupDotHi16",
                        "projection": [["O"], ["G"]],
                        "read-write": True,
                    },
                ],
            },
            "instance": {
                "O": contract["output_rows"],
                "G": contract["groups"],
                "P": contract["packed_words_per_group"],
                "L": contract["codes_per_packed_word"],
            },
        }
    }


def _architecture_yaml(resource_info: dict[str, Any]) -> str:
    # The architecture input is YAML because Timeloop v4 uses tagged hierarchy
    # nodes. The other emitted .yaml files are JSON, which is valid YAML 1.2.
    rdram_words = resource_info["rdram_capacity_bytes"] // 2
    dmem_words = resource_info["rsp_dmem_capacity_bytes"] // 2
    return f"""# Timeloop v4 mapping hierarchy for Tensor64's packed projection contraction.
# The architecture models storage capacity and an abstract 8-lane RSP datapath.
# rsp_command is a loop boundary above DMEM: it groups streaming 32-row tiles
# into a submitted RSP command and carries no storage of its own.
# PI/cartridge service, CPU epilogue, contention, and physical timing remain Tensor64-owned.
architecture:
  version: 0.4
  nodes:
    - !Component
      name: rdram
      class: storage
      attributes:
        depth: {rdram_words}
        width: 16
        datawidth: 16
    - !Container
      name: rsp_command
    - !Component
      name: rsp_dmem
      class: storage
      attributes:
        depth: {dmem_words}
        width: 16
        datawidth: 16
        multiple_buffering: 2
    - !Container
      name: rsp_lanes
      spatial:
        meshX: 8
        meshY: 1
    - !Component
      name: rsp_intmac
      class: intmac
      attributes:
        datawidth: 16
"""


def _write_yaml_subset(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _command_row_options(slab_rows: int, requested: tuple[int, ...] | None) -> list[int]:
    options = requested or (*DEFAULT_COMMAND_ROWS, slab_rows)
    valid = sorted(
        {
            int(rows)
            for rows in options
            if rows > 0 and rows % 32 == 0 and rows <= slab_rows and slab_rows % rows == 0
        }
    )
    if len(valid) < 2:
        raise TimeloopAdapterError(
            f"projection slab has too few legal RSP command row sizes: {valid}"
        )
    return valid


def _candidate(
    *,
    command_rows: int,
    contract: dict[str, Any],
    inspection: dict[str, Any],
    profile: dict[str, Any],
    kernel: dict[str, Any],
    dmem_capacity: int,
) -> dict[str, Any]:
    rows = contract["output_rows"]
    groups = contract["groups"]
    q = contract["group_size"]
    chunks_per_command = command_rows // kernel["rows_per_weight_chunk"]
    calls = (rows // command_rows) * groups
    input_bytes_per_call = q * 2
    output_bytes_per_call = command_rows * 4
    config = {
        "command_rows": command_rows,
        "resident_rows_per_chunk": kernel["rows_per_weight_chunk"],
        "group_loop_order": "group_major_matches_t64f_layout",
        "rsp_simd_lanes": kernel["simd_lanes"],
        "group_size": q,
        "packed_code_word_bits": 16,
        "codes_per_packed_word": 4,
    }
    mapping_id = stable_id(
        "mapping",
        inspection["semantic_op_id"],
        inspection["layout_id"],
        kernel["kernel_id"],
        profile["hardware_profile_id"],
        config,
    )
    candidate_id = stable_id(
        "candidate",
        inspection["model_revision_id"],
        inspection["semantic_op_id"],
        inspection["layout_id"],
        kernel["kernel_id"],
        profile["hardware_profile_id"],
        mapping_id,
    )
    temporal_order = ["O", "G", "P", "L"]
    constraint_doc = {
        "constraints": {
            "version": TIMELOOP_VERSION,
            "targets": [
                {
                    "target": "rsp_lanes",
                    "type": "spatial",
                    "constraints": {
                        "factors": ["O=8", "G=1", "P=1", "L=1"],
                        "permutation": ["O", "G", "P", "L"],
                        "split": 1,
                    },
                },
                {
                    "target": "rsp_dmem",
                    "type": "temporal",
                    "constraints": {
                        "factors": ["O=4", "G=1", "P=16", "L=4"],
                        "permutation": ["L", "P", "O", "G"],
                    },
                },
                {
                    "target": "rsp_command",
                    "type": "temporal",
                    "constraints": {
                        "factors": [
                            f"O={chunks_per_command}",
                            "G=1",
                            "P=1",
                            "L=1",
                        ],
                        "permutation": temporal_order,
                    },
                },
                {
                    "target": "rdram",
                    "type": "temporal",
                    "constraints": {
                        "factors": [
                            f"O={rows // command_rows}",
                            f"G={groups}",
                            "P=1",
                            "L=1",
                        ],
                        "permutation": ["O", "G", "P", "L"],
                    },
                },
            ],
        }
    }
    bytes_per_tile = {
        "packed_weight_words": command_rows * q // 2,
        "activation_q16": input_bytes_per_call,
        "group_dot_int32": output_bytes_per_call,
    }
    dmem = kernel["rsp_dmem_allocation_bytes"]
    if dmem > dmem_capacity:
        raise TimeloopAdapterError(
            f"RSP kernel reserves {dmem} bytes, exceeding DMEM capacity {dmem_capacity}"
        )
    accounting = {
        "rsp_command_count": calls,
        "rsp_command_rows": command_rows,
        "sp_dma_to_dmem_weight_bytes": contract["weight_code_bytes"],
        "sp_dma_to_dmem_activation_bytes": calls * input_bytes_per_call,
        "sp_dma_from_dmem_group_dot_bytes": contract["group_dot_bytes"],
        "sp_dma_total_bytes": (
            contract["weight_code_bytes"]
            + calls * input_bytes_per_call
            + contract["group_dot_bytes"]
        ),
        "rsp_dmem_buffer_allocation_bytes": dmem,
        "rsp_dmem_capacity_bytes": dmem_capacity,
        "rsp_dmem_slack_bytes": dmem_capacity - dmem,
        "bytes_per_command": bytes_per_tile,
        "timing_status": "unmeasured; no duration predicted by this adapter",
    }
    return {
        "mapping_id": mapping_id,
        "candidate_id": candidate_id,
        "name": f"rsp-rows-{command_rows}",
        "model_revision_id": inspection["model_revision_id"],
        "semantic_op_id": inspection["semantic_op_id"],
        "layout_id": inspection["layout_id"],
        "kernel_id": kernel["kernel_id"],
        "hardware_profile_id": profile["hardware_profile_id"],
        "calibration_revision": profile["calibration_revision"],
        "mapping": config,
        "accounting": accounting,
        "constraints": constraint_doc,
        "status": "mapping_only_unmeasured",
    }


def _factor_map(target: dict[str, Any]) -> dict[str, int]:
    result: dict[str, int] = {}
    for factor in target["constraints"]["factors"]:
        rank, value = factor.split("=", 1)
        result[rank] = int(value)
    return result


def validate_mapping_candidates(
    candidates: list[dict[str, Any]],
    *,
    contract: dict[str, Any],
    kernel: dict[str, Any],
    dmem_capacity: int,
    rdram_capacity: int,
) -> None:
    """Check exact rank factorization, traffic bytes, and Tensor64 capacities."""
    expected_dims = {
        "O": contract["output_rows"],
        "G": contract["groups"],
        "P": contract["packed_words_per_group"],
        "L": contract["codes_per_packed_word"],
    }
    for candidate in candidates:
        targets = {
            target["target"]: target
            for target in candidate["constraints"]["constraints"]["targets"]
        }
        spatial = _factor_map(targets["rsp_lanes"])
        dmem = _factor_map(targets["rsp_dmem"])
        command = _factor_map(targets["rsp_command"])
        rdram = _factor_map(targets["rdram"])
        factors = {
            rank: spatial[rank] * dmem[rank] * command[rank] * rdram[rank]
            for rank in expected_dims
        }
        if factors != expected_dims:
            raise TimeloopAdapterError(
                f"{candidate['name']}: mapping factors {factors} do not cover "
                f"the contraction domain {expected_dims}"
            )

        row_tile = candidate["mapping"]["command_rows"]
        if row_tile % kernel["rows_per_weight_chunk"]:
            raise TimeloopAdapterError(f"{candidate['name']}: row tile is not a kernel chunk multiple")
        if command["O"] != row_tile // kernel["rows_per_weight_chunk"]:
            raise TimeloopAdapterError(f"{candidate['name']}: command loop factor disagrees with row tile")
        if kernel["rsp_dmem_allocation_bytes"] > dmem_capacity:
            raise TimeloopAdapterError(f"{candidate['name']}: RSP DMEM capacity exceeded")
        if contract["rdram_projection_working_set_bytes"] > rdram_capacity:
            raise TimeloopAdapterError(f"{candidate['name']}: RDRAM capacity exceeded")

        traffic = candidate["accounting"]
        calls = (contract["output_rows"] // row_tile) * contract["groups"]
        expected_weight_bytes = calls * row_tile * contract["group_size"] // 2
        expected_activation_bytes = calls * contract["group_size"] * 2
        expected_output_bytes = calls * row_tile * 4
        if (
            traffic["rsp_command_count"] != calls
            or traffic["sp_dma_to_dmem_weight_bytes"] != expected_weight_bytes
            or traffic["sp_dma_to_dmem_activation_bytes"] != expected_activation_bytes
            or traffic["sp_dma_from_dmem_group_dot_bytes"] != expected_output_bytes
            or traffic["rsp_dmem_buffer_allocation_bytes"]
            != kernel["rsp_dmem_allocation_bytes"]
        ):
            raise TimeloopAdapterError(f"{candidate['name']}: independent byte ledger mismatch")


def build_timeloop_export(
    *,
    model_path: str | Path,
    layout_path: str | Path,
    pack_path: str | Path,
    resource_manifest_path: str | Path = DEFAULT_PROFILE,
    kernel_source_path: str | Path = DEFAULT_KERNEL,
    command_rows: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """Inspect the persisted ONNX/layout and return v4 inputs plus IDs/accounting."""
    inspection = inspect_projection_artifacts(model_path, layout_path, pack_path)
    layout = load_json(layout_path)
    binding = layout["bindings"][0]
    profile_doc = load_json(resource_manifest_path)
    validate_resource_manifest(profile_doc)
    profile = profile_doc["hardware_profile"]
    resources = {item["id"]: item for item in profile_doc["resources"]}
    contention_groups = profile_doc["contention_groups"]
    shared_rdram_groups = [
        group for group in contention_groups
        if {"cpu", "sp_dma", "pi_dma"}.issubset(set(group["resources"]))
    ]
    if len(shared_rdram_groups) != 1:
        raise TimeloopAdapterError(
            "resource manifest must define exactly one contention group covering CPU, SP DMA, and PI DMA"
        )
    for resource_id in ("rdram", "rsp_dmem", "rsp_imem"):
        if "capacity_bytes" not in resources[resource_id].get("constraints", {}):
            raise TimeloopAdapterError(
                f"resource {resource_id} has no finite capacity for mapping legality"
            )
    rdram_capacity = resources["rdram"]["constraints"]["capacity_bytes"]
    dmem_capacity = resources["rsp_dmem"]["constraints"]["capacity_bytes"]
    imem_capacity = resources["rsp_imem"]["constraints"]["capacity_bytes"]

    entry = find_tensor(pack_path, PROJECTION_TENSOR)
    group_size = binding["quantization"]["group_size"]
    if entry.cols % group_size:
        raise TimeloopAdapterError("projection K extent is not group aligned")
    rows = entry.true_rows
    groups = entry.cols // group_size
    if entry.cols // group_size != 8 or group_size != 64:
        raise TimeloopAdapterError("current RSP vector kernel requires eight 64-value groups")
    packed_words_per_group = group_size // 4
    if entry.code_bytes_total != rows * groups * packed_words_per_group * 2:
        raise TimeloopAdapterError(
            "packed 16-bit code-word accounting disagrees with T64F code bytes"
        )
    expected_metadata_bytes = rows * groups * 2 * 2
    if entry.metadata_bytes_total != expected_metadata_bytes:
        raise TimeloopAdapterError(
            "per-group BF16 scale/bias accounting disagrees with T64F metadata bytes"
        )

    kernel = inspect_rsp_kernel(kernel_source_path)
    if kernel["simd_lanes"] != 8 or kernel["rows_per_weight_chunk"] != 32:
        raise TimeloopAdapterError("projection mapping requires the audited SIMD8/32-row kernel")
    if kernel["rsp_dmem_allocation_bytes"] > dmem_capacity:
        raise TimeloopAdapterError(
            f"RSP state uses {kernel['rsp_dmem_allocation_bytes']} bytes, "
            f"but DMEM has only {dmem_capacity} bytes"
        )

    activation_bytes = entry.cols * 2
    group_dot_bytes = rows * groups * 4
    final_output_bytes = rows * 4
    activation_group_sum_bytes = groups * 4
    projection_working_set = (
        entry.byte_length
        + activation_bytes
        + group_dot_bytes
        + final_output_bytes
        + activation_group_sum_bytes
    )
    if projection_working_set > rdram_capacity:
        raise TimeloopAdapterError(
            f"projection working set {projection_working_set} bytes exceeds "
            f"RDRAM capacity {rdram_capacity}"
        )

    contract = {
        "output_rows": rows,
        "input_columns": entry.cols,
        "groups": groups,
        "group_size": group_size,
        "packed_words_per_group": packed_words_per_group,
        "codes_per_packed_word": 4,
        "weight_code_bytes": entry.code_bytes_total,
        "weight_metadata_bytes": entry.metadata_bytes_total,
        "deployed_parameter_bytes": entry.byte_length,
        "activation_q16_bytes": activation_bytes,
        "group_dot_bytes": group_dot_bytes,
        "final_output_fp32_bytes": final_output_bytes,
        "activation_group_sum_i32_bytes": activation_group_sum_bytes,
        "mac_count": rows * groups * group_size,
        "scalar_multiply_plus_accumulate_count": 2 * rows * groups * group_size,
        "rdram_projection_working_set_bytes": projection_working_set,
        "slab_rows": entry.slab_rows,
        "slab_count": entry.slab_count,
        "slab_bytes": entry.slab_bytes,
        "semantic_quantization": {
            "weights": inspection["weight_quantization"],
            "activations": inspection["activation_quantization"],
            "epilogue": "CPU: scale*group_dot + bias*activation_group_sum; sum groups; apply activation scale",
        },
        "timeloop_compute_scope": "int16 activation times packed uint4 weight code, reduced per row and group",
        "excluded_from_timeloop": [
            "BF16 per-group scales and biases (24,576 deployed bytes)",
            "activation quantization and group sums",
            "CPU affine epilogue and final FP32 output",
            "PI cartridge-to-RDRAM service",
            "physical contention and all timing",
        ],
    }
    if contract["mac_count"] != inspection["logical_weight_elements"]:
        raise TimeloopAdapterError("generated contraction operation count disagrees with ONNX")
    if (
        contract["weight_code_bytes"] + contract["weight_metadata_bytes"]
        != inspection["deployed_parameter_bytes"]
    ):
        raise TimeloopAdapterError("generated deployed parameter bytes disagree with layout overlay")

    problem = _projection_problem(contract)
    mapper = {
        "mapper": {
            "algorithm": "hybrid",
            "optimization_metrics": ["last_level_accesses"],
            "num_threads": 1,
            "search_size": 1000,
            "log_stats": True,
            "log_suboptimal": True,
        }
    }
    mapspace = {"mapspace": {"version": TIMELOOP_VERSION, "template": "perfect"}}
    options = _command_row_options(entry.slab_rows, command_rows)
    candidates = [
        _candidate(
            command_rows=tile_rows,
            contract=contract,
            inspection=inspection,
            profile=profile,
            kernel=kernel,
            dmem_capacity=dmem_capacity,
        )
        for tile_rows in options
    ]
    validate_mapping_candidates(
        candidates,
        contract=contract,
        kernel=kernel,
        dmem_capacity=dmem_capacity,
        rdram_capacity=rdram_capacity,
    )
    candidate_ids = [candidate["candidate_id"] for candidate in candidates]
    mapping_ids = [candidate["mapping_id"] for candidate in candidates]
    if len(set(candidate_ids)) != len(candidate_ids) or len(set(mapping_ids)) != len(mapping_ids):
        raise TimeloopAdapterError("mapping/candidate identifiers are not unique")

    return {
        "artifact_kind": "tensor64_timeloop_v4_projection_export",
        "timeloop_schema_version": TIMELOOP_VERSION,
        "timeloop_inputs": {
            "problem": problem,
            "architecture_yaml": _architecture_yaml(
                {
                    "rdram_capacity_bytes": rdram_capacity,
                    "rsp_dmem_capacity_bytes": dmem_capacity,
                }
            ),
            "mapper": mapper,
            "mapspace": mapspace,
        },
        "workload": {
            key: inspection[key]
            for key in (
                "model_id",
                "model_revision_id",
                "semantic_op_id",
                "tensor_id",
                "layout_id",
                "operator",
                "input_shape",
                "weight_shape",
                "output_shape",
                "deployed_pack_sha256",
                "deployed_parameter_bytes",
            )
        },
        "contract": contract,
        "kernel": kernel,
        "hardware": {
            "hardware_profile_id": profile["hardware_profile_id"],
            "profile_kind": profile["profile_kind"],
            "profile_status": profile["provenance"]["status"],
            "calibration_revision": profile["calibration_revision"],
            "contention_groups": contention_groups,
            "rdram_contention_group_id": shared_rdram_groups[0]["id"],
            "rdram_capacity_bytes": rdram_capacity,
            "rsp_dmem_capacity_bytes": dmem_capacity,
            "rsp_imem_capacity_bytes": imem_capacity,
            "rdram_projection_working_set_bytes": projection_working_set,
            "rsp_dmem_allocation_bytes": kernel["rsp_dmem_allocation_bytes"],
            "rsp_imem_linked_bytes": None,
            "rsp_imem_status": "not verified until linked RSP ELF is measured",
        },
        "validation": {
            "onnx_layout_pack_inspection": True,
            "operation_count_matches_onnx": True,
            "deployed_code_and_metadata_bytes_match_overlay": True,
            "rsp_dmem_capacity_enforced": True,
            "rdram_projection_working_set_enforced": True,
            "mapping_factorizations_and_transfer_bytes_checked": True,
            "rsp_imem_kernel_fit_verified": False,
            "physical_timing_predicted": False,
            "timeloop_search_executed": False,
        },
        "phase2_status": "inputs_and_legal_candidate_mappings_generated; Timeloop search and linked IMEM check pending",
        "candidates": candidates,
    }


def write_timeloop_bundle(
    *,
    pack_path: str | Path,
    output_dir: str | Path,
    model_path: str | Path | None = None,
    layout_path: str | Path | None = None,
    resource_manifest_path: str | Path = DEFAULT_PROFILE,
    kernel_source_path: str | Path = DEFAULT_KERNEL,
    command_rows: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """Persist ONNX/layout lineage, common Timeloop inputs, candidates and ledger."""
    if (model_path is None) != (layout_path is None):
        raise TimeloopAdapterError("model_path and layout_path must be supplied together")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    model_output = output / "projection.onnx"
    layout_output = output / "layout_overlay.json"
    if model_path is None:
        write_projection_model(pack_path, model_output)
        write_layout_overlay(pack_path, layout_output)
    else:
        model_source = Path(model_path)
        layout_source = Path(layout_path)  # type: ignore[arg-type]
        if model_source.resolve() != model_output.resolve():
            shutil.copyfile(model_source, model_output)
        if layout_source.resolve() != layout_output.resolve():
            shutil.copyfile(layout_source, layout_output)

    result = build_timeloop_export(
        model_path=model_output,
        layout_path=layout_output,
        pack_path=pack_path,
        resource_manifest_path=resource_manifest_path,
        kernel_source_path=kernel_source_path,
        command_rows=command_rows,
    )
    manifest_path = output / "manifest.json"
    candidates_root = output / "candidates"
    if manifest_path.is_file():
        try:
            previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            previous = {}
        if (
            isinstance(previous, dict)
            and previous.get("artifact_kind")
            == "tensor64_timeloop_v4_projection_export"
        ):
            current_ids = {item["candidate_id"] for item in result["candidates"]}
            previous_candidates = previous.get("candidates", [])
            if not isinstance(previous_candidates, list):
                previous_candidates = []
            previous_ids = {
                item.get("candidate_id")
                for item in previous_candidates
                if isinstance(item, dict)
            }
            for stale_id in previous_ids - current_ids:
                if not isinstance(stale_id, str) or not re.fullmatch(
                    r"t64:candidate:v1:[0-9a-f]{24}", stale_id
                ):
                    continue
                stale_dir = candidates_root / stale_id
                if stale_dir.is_dir() and stale_dir.resolve().parent == candidates_root.resolve():
                    shutil.rmtree(stale_dir)
    inputs = result["timeloop_inputs"]
    _write_yaml_subset(output / "problem.yaml", inputs["problem"])
    (output / "architecture.yaml").write_text(inputs["architecture_yaml"], encoding="utf-8")
    _write_yaml_subset(output / "mapper.yaml", inputs["mapper"])
    _write_yaml_subset(output / "mapspace.yaml", inputs["mapspace"])
    for candidate in result["candidates"]:
        candidate_dir = output / "candidates" / candidate["candidate_id"]
        _write_yaml_subset(candidate_dir / "constraints.yaml", candidate["constraints"])
        _write_yaml_subset(
            candidate_dir / "candidate.json",
            {key: value for key, value in candidate.items() if key != "constraints"},
        )
    public_result = {key: value for key, value in result.items() if key != "timeloop_inputs"}
    public_result["generated_files"] = {
        "problem": "problem.yaml",
        "architecture": "architecture.yaml",
        "mapper": "mapper.yaml",
        "mapspace": "mapspace.yaml",
        "projection_model": "projection.onnx",
        "layout_overlay": "layout_overlay.json",
        "candidate_directory": "candidates/<candidate_id>/",
    }
    manifest_path.write_text(
        json.dumps(public_result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return public_result


def _parse_row_sizes(value: str | None) -> tuple[int, ...] | None:
    if value is None:
        return None
    try:
        sizes = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    except ValueError as exc:
        raise argparse.ArgumentTypeError("row sizes must be comma-separated integers") from exc
    if not sizes:
        raise argparse.ArgumentTypeError("at least one row size is required")
    return sizes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", required=True, help="deployed T64F model pack")
    parser.add_argument("--output-dir", required=True, help="directory for mapping inputs and ledger")
    parser.add_argument("--model", help="existing semantic ONNX artifact; generated when omitted")
    parser.add_argument("--layout", help="existing physical layout overlay; generated when omitted")
    parser.add_argument("--resource-manifest", default=str(DEFAULT_PROFILE))
    parser.add_argument("--kernel-source", default=str(DEFAULT_KERNEL))
    parser.add_argument(
        "--command-rows",
        type=_parse_row_sizes,
        help="optional comma-separated RSP command row sizes (default is legal 32/64/128/256/full-slab choices)",
    )
    args = parser.parse_args(argv)
    result = write_timeloop_bundle(
        pack_path=args.pack,
        output_dir=args.output_dir,
        model_path=args.model,
        layout_path=args.layout,
        resource_manifest_path=args.resource_manifest,
        kernel_source_path=args.kernel_source,
        command_rows=args.command_rows,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
