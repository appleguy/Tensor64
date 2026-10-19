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
import os
import re
import shutil
import struct
import subprocess
import tempfile
from datetime import datetime, timezone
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
TIMELOOP_IMAGE = (
    "timeloopaccelergy/timeloop-accelergy-pytorch"
    "@sha256:3ecdd68237d34855d2046a551aada00a8a1c0452e5136b62c206113e66647863"
)
TIMELOOP_PLATFORM = "linux/arm64"


class TimeloopAdapterError(ValueError):
    """Raised when the ONNX/layout/resource evidence cannot be mapped safely."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _timeloop_search_id(
    manifest: dict[str, Any], input_sha256: dict[str, str], constraints_sha256: str
) -> str:
    return stable_id(
        "timeloop_search",
        manifest["workload"]["model_revision_id"],
        manifest["workload"]["semantic_op_id"],
        manifest["workload"]["layout_id"],
        TIMELOOP_IMAGE,
        input_sha256,
        constraints_sha256,
    )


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
        "rsp_dmem_source_allocation_bytes": state_bytes + constant_bytes,
        "rsp_imem_linked_bytes": None,
        "rsp_imem_check": "requires linked RSP ELF measurement",
    }


def inspect_rsp_elf(elf_path: str | Path) -> dict[str, Any]:
    """Measure allocated instruction/data sections from a linked N64 RSP ELF."""
    path = Path(elf_path).resolve()
    data = path.read_bytes()
    if len(data) < 52 or data[:4] != b"\x7fELF":
        raise TimeloopAdapterError("linked RSP ELF has no valid ELF32 header")
    if data[4] != 1 or data[5] != 2:
        raise TimeloopAdapterError("linked RSP ELF must use 32-bit big-endian sections")
    section_offset = struct.unpack_from(">I", data, 32)[0]
    section_entry_size = struct.unpack_from(">H", data, 46)[0]
    section_count = struct.unpack_from(">H", data, 48)[0]
    names_index = struct.unpack_from(">H", data, 50)[0]
    if section_entry_size < 40 or section_count < 2 or names_index >= section_count:
        raise TimeloopAdapterError("linked RSP ELF has an invalid section table")
    if section_offset + section_entry_size * section_count > len(data):
        raise TimeloopAdapterError("linked RSP ELF section table is truncated")

    sections = [
        struct.unpack_from(">IIIIIIIIII", data, section_offset + index * section_entry_size)
        for index in range(section_count)
    ]
    names_header = sections[names_index]
    names_start, names_size = names_header[4], names_header[5]
    if names_start + names_size > len(data):
        raise TimeloopAdapterError("linked RSP ELF section-name table is truncated")
    names = data[names_start : names_start + names_size]
    allocated_executable_bytes = 0
    allocated_data_bytes = 0
    named_sizes: dict[str, int] = {}
    for header in sections[1:]:
        name_offset, _section_type, flags, _address, _offset, size = header[:6]
        if name_offset >= len(names):
            raise TimeloopAdapterError("linked RSP ELF has an invalid section-name offset")
        name_end = names.find(b"\0", name_offset)
        if name_end < 0:
            raise TimeloopAdapterError("linked RSP ELF has an unterminated section name")
        name = names[name_offset:name_end].decode("ascii", errors="replace")
        named_sizes[name] = size
        if flags & 0x2:  # SHF_ALLOC
            if flags & 0x4:  # SHF_EXECINSTR
                allocated_executable_bytes += size
            else:
                allocated_data_bytes += size

    if allocated_executable_bytes <= 0 or allocated_data_bytes <= 0:
        raise TimeloopAdapterError("linked RSP ELF has no allocated code or data sections")
    return {
        "rsp_elf_path": str(path),
        "rsp_elf_sha256": _sha256(path),
        "rsp_elf_section_bytes": named_sizes,
        "rsp_imem_linked_bytes": allocated_executable_bytes,
        "rsp_dmem_linked_bytes": allocated_data_bytes,
        "rsp_imem_check": "linked ELF allocated executable sections measured",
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
                        "projection": [[["O"]], [["G"]], [["P"]]],
                    },
                    {
                        "name": "ActivationQ16",
                        "projection": [[["G"]], [["P"]], [["L"]]],
                    },
                    {
                        "name": "GroupDotLo16",
                        "projection": [[["O"]], [["G"]]],
                        "read_write": True,
                    },
                    {
                        "name": "GroupDotHi16",
                        "projection": [[["O"]], [["G"]]],
                        "read_write": True,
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
# The fixed 32-row kernel tile is modeled here; Tensor64's larger RSP command
# batches remain an outer schedule choice and are not a Timeloop hardware level.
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
variables:
  version: 0.4
  # Accelergy requires these global fields. -1 selects its dummy estimates;
  # neither field participates in Tensor64 cost prediction or search ranking.
  global_cycle_seconds: 1e-9
  technology: -1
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
    constraint_doc = {
        "constraints": {
            "version": TIMELOOP_VERSION,
            "targets": [
                {
                    "target": "rsp_lanes",
                    "type": "spatial",
                    "factors": ["O=8", "G=1", "P=1", "L=1"],
                    "permutation": ["O", "G", "P", "L"],
                    "split": 1,
                },
                {
                    "target": "rsp_dmem",
                    "type": "temporal",
                    "factors": ["O=4", "G=1", "P=16", "L=4"],
                    "permutation": ["L", "P", "O", "G"],
                },
                {
                    "target": "rdram",
                    "type": "temporal",
                    "factors": [
                        f"O={rows // kernel['rows_per_weight_chunk']}",
                        f"G={groups}",
                        "P=1",
                        "L=1",
                    ],
                    "permutation": ["O", "G", "P", "L"],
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
        "timeloop_mapping_scope": (
            "fixed 32-row RSP kernel tile over the full projection; command_rows "
            "is a Tensor64 schedule grouping and is intentionally outside Timeloop"
        ),
        "accounting": accounting,
        "constraints": constraint_doc,
        "status": "mapping_only_unmeasured",
    }


def _factor_map(target: dict[str, Any]) -> dict[str, int]:
    result: dict[str, int] = {}
    for factor in target["factors"]:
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
        rdram = _factor_map(targets["rdram"])
        factors = {
            rank: spatial[rank] * dmem[rank] * rdram[rank]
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
        if rdram["O"] != contract["output_rows"] // kernel["rows_per_weight_chunk"]:
            raise TimeloopAdapterError(
                f"{candidate['name']}: Timeloop outer row factor must cover the full projection"
            )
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
    rsp_elf_path: str | Path | None = None,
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
    if rsp_elf_path is not None:
        linked = inspect_rsp_elf(rsp_elf_path)
        kernel.update(linked)
        kernel["rsp_dmem_allocation_bytes"] = max(
            kernel["rsp_dmem_source_allocation_bytes"],
            kernel["rsp_dmem_linked_bytes"],
        )
    if kernel["simd_lanes"] != 8 or kernel["rows_per_weight_chunk"] != 32:
        raise TimeloopAdapterError("projection mapping requires the audited SIMD8/32-row kernel")
    if kernel["rsp_dmem_allocation_bytes"] > dmem_capacity:
        raise TimeloopAdapterError(
            f"RSP state uses {kernel['rsp_dmem_allocation_bytes']} bytes, "
            f"but DMEM has only {dmem_capacity} bytes"
        )
    if (
        kernel["rsp_imem_linked_bytes"] is not None
        and kernel["rsp_imem_linked_bytes"] > imem_capacity
    ):
        raise TimeloopAdapterError(
            f"linked RSP instruction sections use {kernel['rsp_imem_linked_bytes']} bytes, "
            f"exceeding IMEM capacity {imem_capacity}"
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
    mapspace = {"mapspace": {"version": TIMELOOP_VERSION, "template": "ruby"}}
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
            "rsp_imem_linked_bytes": kernel["rsp_imem_linked_bytes"],
            "rsp_imem_status": (
                kernel["rsp_imem_check"]
                if kernel["rsp_imem_linked_bytes"] is not None
                else "not verified until linked RSP ELF is measured"
            ),
            "rsp_dmem_linked_bytes": kernel.get("rsp_dmem_linked_bytes"),
            "rsp_elf_sha256": kernel.get("rsp_elf_sha256"),
        },
        "validation": {
            "onnx_layout_pack_inspection": True,
            "operation_count_matches_onnx": True,
            "deployed_code_and_metadata_bytes_match_overlay": True,
            "rsp_dmem_capacity_enforced": True,
            "rdram_projection_working_set_enforced": True,
            "mapping_factorizations_and_transfer_bytes_checked": True,
            "rsp_imem_kernel_fit_verified": (
                kernel["rsp_imem_linked_bytes"] is not None
                and kernel["rsp_imem_linked_bytes"] <= imem_capacity
                and kernel["rsp_dmem_linked_bytes"] <= dmem_capacity
            ),
            "rsp_linked_elf_resources_verified": (
                kernel["rsp_imem_linked_bytes"] is not None
                and kernel["rsp_imem_linked_bytes"] <= imem_capacity
                and kernel["rsp_dmem_linked_bytes"] <= dmem_capacity
            ),
            "physical_timing_predicted": False,
            "timeloop_search_executed": False,
        },
        "phase2_status": (
            "linked RSP IMEM/DMEM fit verified; Timeloop search pending"
            if kernel["rsp_imem_linked_bytes"] is not None
            else "inputs and legal candidate mappings generated; Timeloop search and linked IMEM check pending"
        ),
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
    rsp_elf_path: str | Path | None = None,
    command_rows: tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """Persist ONNX/layout lineage, common Timeloop inputs, candidates and ledger."""
    if (model_path is None) != (layout_path is None):
        raise TimeloopAdapterError("model_path and layout_path must be supplied together")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    model_output = output / "projection.onnx"
    layout_output = output / "layout_overlay.json"
    linked_rsp_output = output / "rsp_gemv_i4v.elf"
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
        rsp_elf_path=rsp_elf_path,
        command_rows=command_rows,
    )
    if rsp_elf_path is not None:
        shutil.copyfile(rsp_elf_path, linked_rsp_output)
        result["kernel"]["rsp_elf_bundle_path"] = linked_rsp_output.name
    manifest_path = output / "manifest.json"
    candidates_root = output / "candidates"
    previous: dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            previous = {}
        if not isinstance(previous, dict):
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
    if rsp_elf_path is not None:
        public_result["generated_files"]["linked_rsp_elf"] = linked_rsp_output.name
    previous_runs = previous.get("timeloop_search_runs", [])
    if not isinstance(previous_runs, list):
        previous_runs = []
    if previous_runs:
        input_sha256 = {
            name: _sha256(output / name)
            for name in ("problem.yaml", "architecture.yaml", "mapper.yaml", "mapspace.yaml")
        }
        constraints_sha256 = _sha256(
            candidates_root
            / result["candidates"][0]["candidate_id"]
            / "constraints.yaml"
        )
        current_search_id = _timeloop_search_id(
            public_result, input_sha256, constraints_sha256
        )
        current_candidate_ids = [item["candidate_id"] for item in result["candidates"]]
        current_search = any(
            isinstance(run, dict)
            and run.get("status") == "completed"
            and run.get("search_id") == current_search_id
            and run.get("candidate_ids_supported") == current_candidate_ids
            for run in previous_runs
        )
        public_result["timeloop_search_runs"] = previous_runs
        public_result["validation"]["timeloop_search_executed"] = current_search
        if current_search:
            public_result["generated_files"]["timeloop_search_directory"] = "timeloop-search/"
        linked_fit = public_result["validation"].get("rsp_linked_elf_resources_verified")
        public_result["phase2_status"] = (
            "legal candidate mappings and Timeloop search verified; linked RSP IMEM/DMEM fit verified"
            if current_search and linked_fit
            else "legal candidate mappings and Timeloop search verified; linked IMEM check pending"
            if current_search
            else "linked RSP IMEM/DMEM fit verified; Timeloop search pending"
            if linked_fit
            else "inputs and legal candidate mappings generated; Timeloop search and linked IMEM check pending"
        )
    manifest_path.write_text(
        json.dumps(public_result, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return public_result


def _parse_timeloop_stats(stats_text: str) -> dict[str, Any]:
    """Extract only operation, mapping-cycle, and RDRAM/DMEM footprint fields."""
    computes_match = re.search(r"Computes\s+\(total\)\s*:\s*(\d+)", stats_text)
    cycles_match = re.search(r"(?m)^Cycles:\s*(\d+)\s*$", stats_text)
    if not computes_match or not cycles_match:
        raise TimeloopAdapterError("Timeloop stats are missing total computes or mapping cycles")

    rdram_match = re.search(
        r"(?ms)^=== rdram ===\s*(.*?)(?=^Networks\b|\Z)", stats_text
    )
    dmem_match = re.search(
        r"(?ms)^=== rsp_dmem ===\s*(.*?)(?=^=== rdram ===|\Z)", stats_text
    )
    if not rdram_match or not dmem_match:
        raise TimeloopAdapterError("Timeloop stats are missing RDRAM or RSP DMEM levels")

    def dataspace_value(section: str, name: str, field: str) -> int:
        match = re.search(
            rf"(?ms)^\s*{re.escape(name)}:\s*\n(.*?)(?=^\s*[A-Z][A-Za-z0-9_]*:\s*$|\Z)",
            section,
        )
        if not match:
            raise TimeloopAdapterError(f"Timeloop stats are missing dataspace {name}")
        value = re.search(rf"(?m)^\s*{re.escape(field)}\s*:\s*(\d+)\s*$", match.group(1))
        if not value:
            raise TimeloopAdapterError(
                f"Timeloop stats are missing {field} for dataspace {name}"
            )
        return int(value.group(1))

    rdram_words = {
        name: dataspace_value(rdram_match.group(1), name, "Partition size")
        for name in ("WeightWordsU16", "ActivationQ16", "GroupDotLo16", "GroupDotHi16")
    }
    dmem_used_words = sum(
        dataspace_value(dmem_match.group(1), name, "Utilized capacity")
        for name in ("WeightWordsU16", "ActivationQ16", "GroupDotLo16", "GroupDotHi16")
    )
    effective_match = re.search(
        r"(?m)^\s*Effective size\s*:\s*(\d+)\s*$", dmem_match.group(1)
    )
    if not effective_match:
        raise TimeloopAdapterError("Timeloop stats are missing effective RSP DMEM capacity")
    return {
        "computes": int(computes_match.group(1)),
        "analytical_cycles": int(cycles_match.group(1)),
        "rdram_unique_words_16bit": rdram_words,
        "rsp_dmem_utilized_words": dmem_used_words,
        "rsp_dmem_effective_words": int(effective_match.group(1)),
    }


def run_timeloop_search(bundle_dir: str | Path, *, docker_executable: str = "docker") -> dict[str, Any]:
    """Run the pinned Timeloop v4 mapper in Docker and bind its result to the bundle.

    Timeloop/Accelergy search evidence is analytical mapping evidence only. The
    dummy Accelergy technology/cycle values satisfy the tool's schema; neither
    its energy outputs nor its cycle count is an N64 timing estimate.
    """
    bundle = Path(bundle_dir).resolve()
    manifest_path = bundle / "manifest.json"
    if not manifest_path.is_file():
        raise TimeloopAdapterError(f"mapping bundle has no manifest: {bundle}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TimeloopAdapterError(f"cannot read mapping manifest: {exc}") from exc
    if manifest.get("artifact_kind") != "tensor64_timeloop_v4_projection_export":
        raise TimeloopAdapterError("search input is not a Tensor64 Timeloop projection bundle")
    candidates = manifest.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        raise TimeloopAdapterError("mapping bundle contains no candidate mappings")

    input_names = ("problem.yaml", "architecture.yaml", "mapper.yaml", "mapspace.yaml")
    input_paths = {name: bundle / name for name in input_names}
    constraint_paths = {
        candidate["candidate_id"]: bundle / "candidates" / candidate["candidate_id"] / "constraints.yaml"
        for candidate in candidates
    }
    for path in (*input_paths.values(), *constraint_paths.values()):
        if not path.is_file():
            raise TimeloopAdapterError(f"Timeloop search input is missing: {path}")
    constraint_hashes = {_sha256(path) for path in constraint_paths.values()}
    if len(constraint_hashes) != 1:
        raise TimeloopAdapterError(
            "candidate Timeloop constraints differ; this runner expects one shared RSP microtile search"
        )

    input_sha256 = {name: _sha256(path) for name, path in input_paths.items()}
    constraints_sha256 = next(iter(constraint_hashes))
    search_id = _timeloop_search_id(manifest, input_sha256, constraints_sha256)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_dir = bundle / "timeloop-search" / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    stage_parent = Path(os.environ.get("T64_WORK", "/Volumes/NVM/AI Coding Projects/Tensor64-work")) / "tl"
    stage_parent.mkdir(parents=True, exist_ok=True)
    if not stage_parent.is_dir():
        raise TimeloopAdapterError("Docker shared-volume staging directory is unavailable")

    try:
        with tempfile.TemporaryDirectory(prefix="t64-timeloop-", dir=stage_parent) as temporary:
            stage = Path(temporary)
            output = stage / "output"
            output.mkdir()
            for name, source in input_paths.items():
                shutil.copyfile(source, stage / name)
            first_candidate = candidates[0]
            constraint_source = constraint_paths[first_candidate["candidate_id"]]
            shutil.copyfile(constraint_source, stage / "constraints.yaml")
            container_command = [
                "/usr/local/bin/tl",
                "-o",
                "/work/output",
                "mapper",
                "/work/problem.yaml",
                "/work/architecture.yaml",
                "/work/constraints.yaml",
                "/work/mapper.yaml",
                "/work/mapspace.yaml",
            ]
            docker_command = [
                docker_executable,
                "run",
                "--rm",
                "--platform",
                TIMELOOP_PLATFORM,
                "--volume",
                f"{stage}:/work",
                "--workdir",
                "/work",
                "--entrypoint",
                container_command[0],
                TIMELOOP_IMAGE,
                *container_command[1:],
            ]
            completed = subprocess.run(
                docker_command,
                check=False,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            (run_dir / "search.log").write_text(completed.stdout, encoding="utf-8")
            staged_output = stage / "output"
            final_output = run_dir / "output"
            if staged_output.is_dir():
                shutil.copytree(staged_output, final_output)
            if completed.returncode != 0:
                failure = {
                    "status": "failed",
                    "returncode": completed.returncode,
                    "image": TIMELOOP_IMAGE,
                    "platform": TIMELOOP_PLATFORM,
                    "search_id": search_id,
                }
                (run_dir / "result.json").write_text(
                    json.dumps(failure, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                raise TimeloopAdapterError(
                    f"Timeloop v4 search failed (return code {completed.returncode}); "
                    f"preserved logs at {run_dir}"
                )

            stats_path = final_output / "timeloop-mapper.stats.txt"
            if not stats_path.is_file():
                raise TimeloopAdapterError(
                    f"Timeloop v4 search did not emit stats; preserved logs at {run_dir}"
                )
            parsed = _parse_timeloop_stats(stats_path.read_text(encoding="utf-8"))
            contract = manifest["contract"]
            expected_words = {
                "WeightWordsU16": contract["weight_code_bytes"] // 2,
                "ActivationQ16": contract["activation_q16_bytes"] // 2,
                "GroupDotLo16": contract["output_rows"] * contract["groups"],
                "GroupDotHi16": contract["output_rows"] * contract["groups"],
            }
            if parsed["computes"] != contract["mac_count"]:
                raise TimeloopAdapterError(
                    f"Timeloop operation count {parsed['computes']} disagrees with "
                    f"Tensor64/ONNX count {contract['mac_count']}"
                )
            if parsed["rdram_unique_words_16bit"] != expected_words:
                raise TimeloopAdapterError(
                    "Timeloop RDRAM dataspace footprint disagrees with the independent "
                    f"Tensor64 ledger: {parsed['rdram_unique_words_16bit']} != {expected_words}"
                )
            if parsed["rsp_dmem_utilized_words"] > parsed["rsp_dmem_effective_words"]:
                raise TimeloopAdapterError(
                    "Timeloop mapping exceeds its effective RSP DMEM capacity"
                )

            result = {
                "schema_version": 1,
                "status": "completed",
                "search_id": search_id,
                "image": TIMELOOP_IMAGE,
                "platform": TIMELOOP_PLATFORM,
                "timeloop_version": TIMELOOP_VERSION,
                "optimization_metric": "last_level_accesses",
                "search_scope": (
                    "one shared fixed 32-row RSP microtile search; candidate command_rows "
                    "batching remains Tensor64 schedule metadata"
                ),
                "candidate_ids_supported": [item["candidate_id"] for item in candidates],
                "input_sha256": {
                    **input_sha256,
                    "constraints.yaml": constraints_sha256,
                },
                "checks": {
                    "operations_match_tensor64_and_onnx": True,
                    "rdram_unique_dataspace_bytes_match_tensor64": True,
                    "rsp_dmem_capacity_legal": True,
                },
                "timeloop_analytical_result": {
                    "computes": parsed["computes"],
                    "cycles": parsed["analytical_cycles"],
                    "cycle_domain": "timeloop_analytical_only",
                    "rdram_unique_words_16bit": parsed["rdram_unique_words_16bit"],
                    "rsp_dmem_utilized_words": parsed["rsp_dmem_utilized_words"],
                    "rsp_dmem_effective_words": parsed["rsp_dmem_effective_words"],
                },
                "accelergy_placeholder_values_used": True,
                "energy_estimates_authoritative": False,
                "physical_timing_oracle": False,
                "result_directory": f"timeloop-search/runs/{run_id}/output",
                "search_log": f"timeloop-search/runs/{run_id}/search.log",
            }
            (run_dir / "result.json").write_text(
                json.dumps(result, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
    except OSError as exc:
        (run_dir / "error.txt").write_text(str(exc) + "\n", encoding="utf-8")
        raise TimeloopAdapterError(f"unable to run or preserve Timeloop output: {exc}") from exc

    manifest.setdefault("timeloop_search_runs", []).append(result)
    manifest["validation"]["timeloop_search_executed"] = True
    manifest["phase2_status"] = (
        "legal candidate mappings and Timeloop search verified; linked RSP IMEM/DMEM fit verified"
        if manifest["validation"].get("rsp_linked_elf_resources_verified")
        else "legal candidate mappings and Timeloop search verified; linked IMEM check pending"
    )
    manifest.setdefault("generated_files", {})["timeloop_search_directory"] = "timeloop-search/"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result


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
        "--rsp-elf",
        help="optional linked RSP ucode ELF; measures actual allocated IMEM and DMEM sections",
    )
    parser.add_argument(
        "--command-rows",
        type=_parse_row_sizes,
        help="optional comma-separated RSP command row sizes (default is legal 32/64/128/256/full-slab choices)",
    )
    parser.add_argument(
        "--run-search",
        action="store_true",
        help="run the pinned Timeloop v4 Docker image and validate operation/byte/resource results",
    )
    args = parser.parse_args(argv)
    result = write_timeloop_bundle(
        pack_path=args.pack,
        output_dir=args.output_dir,
        model_path=args.model,
        layout_path=args.layout,
        resource_manifest_path=args.resource_manifest,
        kernel_source_path=args.kernel_source,
        rsp_elf_path=args.rsp_elf,
        command_rows=args.command_rows,
    )
    if args.run_search:
        run_timeloop_search(args.output_dir)
        result = load_json(Path(args.output_dir) / "manifest.json")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
