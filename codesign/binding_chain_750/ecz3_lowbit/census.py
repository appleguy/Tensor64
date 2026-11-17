"""Census INT4 representability and per-token PI traffic in a built G5L2 image."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from benchmarks.n64.g3_champ16k_runtime_v1.pack_paired_gemv import pack_matrix  # noqa: I001
from scripts import x5v6_moe


BASELINE_PI_BYTES_PER_TOKEN = 14_757_760
MS_PER_MB = 51.37
SHARED_MATRICES = (
    ("wq", "attn.q_proj", "attn", "q_proj"),
    ("wk", "attn.k_proj", "attn", "k_proj"),
    ("wv", "attn.v_proj", "attn", "v_proj"),
    ("wo", "attn.o_proj", "attn", "o_proj"),
    ("wg", "shared_ffn.gate_proj", "shared_ffn", "gate_proj"),
    ("wu", "shared_ffn.up_proj", "shared_ffn", "up_proj"),
    ("wd", "shared_ffn.down_proj", "shared_ffn", "down_proj"),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def align64(value: int) -> int:
    return (value + 63) & ~63


def scan_codes(data: bytes) -> tuple[int, int]:
    packed = np.frombuffer(data, dtype=np.uint8)
    high = packed >> 4
    low = packed & 15
    escaped = np.count_nonzero((high < 4) | (high > 11))
    escaped += np.count_nonzero((low < 4) | (low > 11))
    return int(escaped), int(packed.size * 2)


def count_fields(rows: int, cols: int) -> tuple[int, int]:
    if rows % 8 or cols % 64:
        raise ValueError(f"INT4 matrix is not tiled: {rows}x{cols}")
    return rows * cols // 2, (rows // 8) * (cols // 64) * 2


def flag_value(flags: list[str], prefix: str, fallback: int | None = None) -> int:
    for flag in flags:
        if flag.startswith(prefix):
            return int(flag.split("=", 1)[1], 0)
    if fallback is None:
        raise ValueError(f"build manifest lacks {prefix}")
    return fallback


def matrix_row(
    *,
    name: str,
    source_tensor: str,
    part: str,
    rows: int,
    cols: int,
    code: bytes,
    scales: bytes,
    role: str,
    read_count: int,
) -> dict:
    escaped, values = scan_codes(code)
    code_bytes, scale_bytes = count_fields(rows, cols)
    if len(code) != code_bytes or len(scales) != scale_bytes:
        raise ValueError(f"{name}: matrix extent disagrees with {rows}x{cols}")
    int3_bytes = math.ceil(rows * cols * 3 / 8)
    return {
        "name": name,
        "source_tensor": source_tensor,
        "part": part,
        "role": role,
        "shape": [rows, cols],
        "read_count_per_token": read_count,
        "bytes_per_read": code_bytes + scale_bytes,
        "code_bytes_per_read": code_bytes,
        "scale_bytes_per_read": scale_bytes,
        "streamed_bytes_per_token": read_count * (code_bytes + scale_bytes),
        "values": values,
        "outside_int3_values": escaped,
        "outside_int3_fraction": escaped / values if values else 0.0,
        "fully_int3_representable": escaped == 0,
        "int3_code_bytes_per_read": int3_bytes,
        "int3_savings_bytes_per_read": code_bytes - int3_bytes,
        "potential_int3_savings_bytes_per_token": read_count
        * (code_bytes - int3_bytes),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", required=True, type=Path)
    parser.add_argument("--export", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)

    try:
        build_dir = args.build.absolute()
        export_dir = args.export.absolute()
        manifest = json.loads((build_dir / "manifest.json").read_text(encoding="utf-8"))
        export_manifest_path = export_dir / "manifest.json"
        trained = manifest["g3_runtime"]["trained_export"]
        if sha256(export_manifest_path) != trained["export_manifest_sha256"]:
            raise ValueError("export manifest SHA does not match the real build")

        build_flags = manifest["build_flags"]
        model_dim = flag_value(build_flags, "-DE_D_CFG=")
        ffn_dim = flag_value(build_flags, "-DE_F_CFG=")
        expert_dim = flag_value(
            build_flags, "-DX5V6_MOE_EXPERT=", manifest["moe_expert"]
        )
        experts = int(manifest["moe_e"])
        groups = int(manifest["groups"])
        layers_per_group = int(manifest["layers_per_group"])
        loops = int(manifest["loops_per_group"])
        if (
            model_dim,
            ffn_dim,
            expert_dim,
            experts,
            groups,
            layers_per_group,
            loops,
        ) != (640, 576, 512, 10, 5, 2, 2):
            raise ValueError(
                "real build geometry differs from the expected G5L2/10-expert census"
            )

        build_fsroot = build_dir / "build" / "obj" / "fsroot"
        source_sections = {item["section"]: item for item in trained["sections"]}
        build_source_hashes = manifest["source_hashes"]
        tensor_rows: list[dict] = []
        float_rows: list[dict] = []
        expert_slice_rows: list[dict] = []
        record_rows: list[dict] = []
        runtime_stream_bytes = 0
        escaped_total = 0
        values_total = 0
        exact_shared_savings = 0
        exact_expert_family_savings = 0
        exact_expert_route_upperbound = 0
        route_dependent_exact_candidates = False

        for group in range(groups):
            core_name = f"x5v6_core_{group}.bin"
            source_path = export_dir / core_name
            built_path = build_fsroot / core_name
            source_section = source_sections[core_name]
            if (
                source_path.stat().st_size != source_section["bytes"]
                or sha256(source_path) != source_section["sha256"]
            ):
                raise ValueError(f"{core_name}: export does not match build provenance")
            built_hash = build_source_hashes.get(f"asset:{core_name}")
            if built_hash is None or sha256(built_path) != built_hash:
                raise ValueError(
                    f"{core_name}: actual built asset does not match its build manifest"
                )
            source_blob = source_path.read_bytes()
            built_blob = built_path.read_bytes()
            source_records = x5v6_moe.validate_group(source_blob, experts, model_dim)
            built_records = x5v6_moe.validate_group(built_blob, experts, model_dim)

            for local, (source_record, record) in enumerate(
                zip(source_records, built_records, strict=True)
            ):
                layer = group * layers_per_group + local
                if (
                    record["shared_bytes"] != source_record["shared_bytes"]
                    or record["expert_bytes"] != source_record["expert_bytes"]
                ):
                    raise ValueError(
                        f"layer {layer}: build and export record sizes differ"
                    )
                shared_bytes = record["shared_bytes"]
                expert_bytes = record["expert_bytes"]
                runtime_stream_bytes += shared_bytes + expert_bytes

                cursor = 0
                matrix_bytes = 0
                for index, (short, path, family, tensor) in enumerate(SHARED_MATRICES):
                    if index in (5, 6):
                        cursor += int(manifest["ffn_data_pad_bytes_per_boundary"])
                    rows, cols = {
                        "wq": (512, model_dim),
                        "wk": (128, model_dim),
                        "wv": (128, model_dim),
                        "wo": (model_dim, 512),
                        "wg": (ffn_dim, model_dim),
                        "wu": (ffn_dim, model_dim),
                        "wd": (model_dim, ffn_dim),
                    }[short]
                    code_bytes, scale_bytes = count_fields(rows, cols)
                    code_at = record["shared_off"] + cursor
                    source_code_at = source_record["shared_off"] + cursor
                    cursor = align64(cursor + code_bytes)
                    scale_at = record["shared_off"] + cursor
                    source_scale_at = source_record["shared_off"] + cursor
                    cursor = align64(cursor + scale_bytes)
                    source_codes = source_blob[
                        source_code_at : source_code_at + code_bytes
                    ]
                    if (
                        pack_matrix(source_codes, rows, cols)
                        != built_blob[code_at : code_at + code_bytes]
                    ):
                        raise ValueError(
                            f"layer {layer} {short}: built paired codes do not match exported tensor"
                        )
                    source_scales = source_blob[
                        source_scale_at : source_scale_at + scale_bytes
                    ]
                    if source_scales != built_blob[scale_at : scale_at + scale_bytes]:
                        raise ValueError(
                            f"layer {layer} {short}: built scales differ from exported tensor"
                        )
                    item = matrix_row(
                        name=f"blocks.{layer}.{path}.weight",
                        source_tensor=f"blocks.{layer}.{path}.weight",
                        part=short,
                        rows=rows,
                        cols=cols,
                        code=source_codes,
                        scales=source_scales,
                        role="shared",
                        read_count=1,
                    )
                    tensor_rows.append(item)
                    matrix_bytes += code_bytes + scale_bytes
                    escaped_total += item["outside_int3_values"]
                    values_total += item["values"]
                    if item["fully_int3_representable"]:
                        exact_shared_savings += item[
                            "potential_int3_savings_bytes_per_token"
                        ]

                for float_name in ("attn_norm", "ffn_norm"):
                    cursor += model_dim * 4
                    cursor = align64(cursor)
                    float_rows.append(
                        {
                            "name": f"blocks.{layer}.{float_name}.weight",
                            "shape": [model_dim],
                            "read_count_per_token": 1,
                            "bytes_per_read": model_dim * 4,
                            "streamed_bytes_per_token": model_dim * 4,
                        }
                    )
                for loop in range(loops):
                    step = (
                        group * loops * layers_per_group
                        + loop * layers_per_group
                        + local
                    )
                    cursor += model_dim * 4
                    cursor = align64(cursor)
                    float_rows.append(
                        {
                            "name": f"step_embed.weight[{step}]",
                            "shape": [model_dim],
                            "read_count_per_token": 1,
                            "bytes_per_read": model_dim * 4,
                            "streamed_bytes_per_token": model_dim * 4,
                        }
                    )
                record_end = cursor
                if record_end > shared_bytes or shared_bytes - record_end >= 64:
                    raise ValueError(
                        f"layer {layer}: shared record map does not match runtime"
                    )
                padding = shared_bytes - (matrix_bytes + model_dim * 4 * (2 + loops))
                record_rows.append(
                    {
                        "layer": layer,
                        "shared_record_bytes_per_token": shared_bytes,
                        "int4_tensor_bytes_per_token": matrix_bytes,
                        "float_tensor_bytes_per_token": model_dim * 4 * (2 + loops),
                        "alignment_padding_bytes_per_token": padding,
                        "routed_expert_record_bytes_per_token": expert_bytes,
                    }
                )

                expert_family_items: dict[int, list[dict]] = {
                    expert: [] for expert in range(experts)
                }
                for expert in range(experts):
                    expert_base = record["expert_off"] + expert * expert_bytes
                    e_cursor = 0
                    for part in ("wg", "wu", "wd"):
                        rows, cols = (
                            (expert_dim, model_dim)
                            if part != "wd"
                            else (model_dim, expert_dim)
                        )
                        code_bytes, scale_bytes = count_fields(rows, cols)
                        e_cursor = align64(e_cursor)
                        code_at = expert_base + e_cursor
                        source_expert_base = (
                            source_record["expert_off"] + expert * expert_bytes
                        )
                        source_code_at = source_expert_base + e_cursor
                        e_cursor = align64(e_cursor + code_bytes)
                        scale_at = expert_base + e_cursor
                        source_scale_at = source_expert_base + e_cursor
                        e_cursor = align64(e_cursor + scale_bytes)
                        source_codes = source_blob[
                            source_code_at : source_code_at + code_bytes
                        ]
                        if (
                            pack_matrix(source_codes, rows, cols)
                            != built_blob[code_at : code_at + code_bytes]
                        ):
                            raise ValueError(
                                f"layer {layer} expert {expert} {part}: paired codes do not match export"
                            )
                        source_scales = source_blob[
                            source_scale_at : source_scale_at + scale_bytes
                        ]
                        if (
                            source_scales
                            != built_blob[scale_at : scale_at + scale_bytes]
                        ):
                            raise ValueError(
                                f"layer {layer} expert {expert} {part}: scales differ from export"
                            )
                        source_tensor = (
                            f"blocks.{layer}.experts.w_down.weight"
                            if part == "wd"
                            else f"blocks.{layer}.experts.w_gate_up.weight"
                        )
                        item = matrix_row(
                            name=f"blocks.{layer}.experts.{expert}.{part}",
                            source_tensor=source_tensor,
                            part=part,
                            rows=rows,
                            cols=cols,
                            code=source_codes,
                            scales=source_scales,
                            role="routed_expert_slice",
                            read_count=0,
                        )
                        expert_family_items[expert].append(item)
                        expert_slice_rows.append(item)
                    if align64(e_cursor) != expert_bytes:
                        raise ValueError(
                            f"layer {layer} expert {expert}: matrix map does not match record"
                        )

                layer_route_savings = {expert: 0 for expert in range(experts)}
                for part in ("wg", "wu", "wd"):
                    family_slices = [
                        expert_family_items[e][("wg", "wu", "wd").index(part)]
                        for e in range(experts)
                    ]
                    merged = {
                        "outside_int3_values": sum(
                            item["outside_int3_values"] for item in family_slices
                        ),
                        "values": sum(item["values"] for item in family_slices),
                    }
                    exact = merged["outside_int3_values"] == 0
                    template = family_slices[0]
                    family = dict(template)
                    family.update(
                        {
                            "name": f"blocks.{layer}.experts.{part}.routed_id_family",
                            "source_tensor": template["source_tensor"],
                            "role": "routed_expert_id_family",
                            "shape": [experts, *template["shape"]],
                            "read_count_per_token": 1,
                            "bytes_per_read": template["bytes_per_read"],
                            "streamed_bytes_per_token": template["bytes_per_read"],
                            "int3_savings_bytes_per_routed_read": template[
                                "int3_savings_bytes_per_read"
                            ],
                            "potential_int3_savings_bytes_per_token": template[
                                "int3_savings_bytes_per_read"
                            ],
                            "values": merged["values"],
                            "outside_int3_values": merged["outside_int3_values"],
                            "outside_int3_fraction": merged["outside_int3_values"]
                            / merged["values"],
                            "fully_int3_representable": exact,
                            "expert_ids": [
                                {
                                    "id": item["name"].split(".")[3],
                                    "outside_int3_values": item["outside_int3_values"],
                                    "values": item["values"],
                                    "outside_int3_fraction": item[
                                        "outside_int3_fraction"
                                    ],
                                    "fully_int3_representable": item[
                                        "fully_int3_representable"
                                    ],
                                    "int3_savings_bytes_per_routed_read": item[
                                        "int3_savings_bytes_per_read"
                                    ],
                                }
                                for item in family_slices
                            ],
                        }
                    )
                    tensor_rows.append(family)
                    escaped_total += merged["outside_int3_values"]
                    values_total += merged["values"]
                    if exact:
                        exact_expert_family_savings += family[
                            "potential_int3_savings_bytes_per_token"
                        ]
                    else:
                        exact_experts = [
                            item
                            for item in family_slices
                            if item["fully_int3_representable"]
                        ]
                        if exact_experts:
                            route_dependent_exact_candidates = True
                            for item in exact_experts:
                                expert_id = int(item["name"].split(".")[3])
                                layer_route_savings[expert_id] += item[
                                    "int3_savings_bytes_per_read"
                                ]
                exact_expert_route_upperbound += max(layer_route_savings.values())

        baseline = sum(
            row["shared_record_bytes_per_token"]
            + row["routed_expert_record_bytes_per_token"]
            for row in record_rows
        )
        if baseline != BASELINE_PI_BYTES_PER_TOKEN or runtime_stream_bytes != baseline:
            raise ValueError(
                f"runtime read census {runtime_stream_bytes} != known PI/token {BASELINE_PI_BYTES_PER_TOKEN}"
            )
        if sum(row["streamed_bytes_per_token"] for row in float_rows) != sum(
            row["float_tensor_bytes_per_token"] for row in record_rows
        ):
            raise ValueError("float-tensor read accounting does not reconcile")

        exact_route_independent_savings = (
            exact_shared_savings + exact_expert_family_savings
        )
        exact_saved = (
            None
            if route_dependent_exact_candidates
            else exact_route_independent_savings
        )
        exact_upper = exact_route_independent_savings + exact_expert_route_upperbound
        lossy_candidates = [
            row
            for row in tensor_rows
            if row["role"] in ("shared", "routed_expert_id_family")
            and row["potential_int3_savings_bytes_per_token"] > 0
        ]
        lossy_candidates.sort(
            key=lambda row: (
                row["outside_int3_values"]
                / row["potential_int3_savings_bytes_per_token"],
                row["name"],
            )
        )
        lossy_clip_plans = {}
        for target_fraction in (0.10, 0.25):
            target_bytes = math.ceil(baseline * target_fraction)
            selected = []
            saved_bytes = 0
            clipped_values = 0
            selected_values = 0
            for row in lossy_candidates:
                selected.append(row)
                saved_bytes += row["potential_int3_savings_bytes_per_token"]
                clipped_values += row["outside_int3_values"]
                selected_values += row["values"]
                if saved_bytes >= target_bytes:
                    break
            lossy_clip_plans[f"{int(target_fraction * 100)}_percent"] = {
                "target_pi_reduction_fraction": target_fraction,
                "required_saved_bytes_per_token": target_bytes,
                "reachable_by_whole_matrix_int3": saved_bytes >= target_bytes,
                "potential_all_matrix_int3_saved_bytes_per_token": sum(
                    row["potential_int3_savings_bytes_per_token"]
                    for row in lossy_candidates
                ),
                "selected_matrix_or_routed_family_count": len(selected),
                "saved_bytes_per_token": saved_bytes,
                "remaining_required_bytes_per_token": max(
                    0, target_bytes - saved_bytes
                ),
                "raw_pi_time_ceiling_ms_per_token": saved_bytes / 1_000_000 * MS_PER_MB,
                "hard_clip_outside_int3_values": clipped_values,
                "selected_source_values": selected_values,
                "hard_clip_fraction_of_selected_values": clipped_values
                / selected_values
                if selected_values
                else 0,
                "selected_tensors": [row["name"] for row in selected],
                "selection_rule": "greedy lowest out-of-range source-code count per byte saved; whole matrices/families only",
                "accuracy_cost_per_token": "not measured; requires a lossy low-bit build and fresh 128-token host replay/expected",
            }
        summary = {
            "layers": groups * layers_per_group,
            "shared_int4_tensor_count": groups
            * layers_per_group
            * len(SHARED_MATRICES),
            "routed_expert_matrix_slices_scanned": len(expert_slice_rows),
            "routed_expert_families": groups * layers_per_group * 3,
            "baseline_pi_bytes_per_token": baseline,
            "shared_record_bytes_per_token": sum(
                row["shared_record_bytes_per_token"] for row in record_rows
            ),
            "routed_expert_record_bytes_per_token": sum(
                row["routed_expert_record_bytes_per_token"] for row in record_rows
            ),
            "int4_tensor_bytes_per_token": sum(
                row["streamed_bytes_per_token"] for row in tensor_rows
            ),
            "float_tensor_bytes_per_token": sum(
                row["streamed_bytes_per_token"] for row in float_rows
            ),
            "alignment_padding_bytes_per_token": sum(
                row["alignment_padding_bytes_per_token"] for row in record_rows
            ),
            "outside_int3_values": escaped_total,
            "int4_values_scanned": values_total,
            "outside_int3_fraction": escaped_total / values_total,
            "fully_int3_representable_tensor_count": sum(
                1
                for row in tensor_rows
                if row["role"] == "shared" and row["fully_int3_representable"]
            ),
            "fully_int3_representable_expert_slice_count": sum(
                1 for row in expert_slice_rows if row["fully_int3_representable"]
            ),
            "exact_shared_subset_saved_bytes_per_token": exact_shared_savings,
            "exact_shared_subset_saved_fraction_of_pi": exact_shared_savings / baseline,
            "exact_full_expert_family_saved_bytes_per_token": exact_expert_family_savings,
            "exact_route_independent_saved_bytes_per_token": exact_route_independent_savings,
            "exact_subset_saved_bytes_per_token": exact_saved,
            "exact_subset_saved_fraction_of_pi": exact_saved / baseline
            if exact_saved is not None
            else None,
            "exact_subset_upper_bound_saved_bytes_per_token": exact_upper,
            "exact_subset_upper_bound_fraction_of_pi": exact_upper / baseline,
            "exact_subset_upper_bound_requires_expert_route_histogram": route_dependent_exact_candidates,
            "exact_routed_slice_savings_upper_bound_bytes_per_token": exact_expert_route_upperbound,
            "lossy_hard_clipping_plans": lossy_clip_plans,
            "time_saving_upper_bound_ms_per_token": exact_upper / 1_000_000 * MS_PER_MB,
        }
        output = {
            "schema": "t64-ecz3-lowbit-census-v1",
            "build_id": manifest["rom_build_id"],
            "build_path": str(build_dir),
            "export_path": str(export_dir),
            "build_manifest_sha256": sha256(build_dir / "manifest.json"),
            "export_manifest_sha256": sha256(export_manifest_path),
            "pi_cost_ms_per_decimal_mb": MS_PER_MB,
            "int3_signed_code_domain": [-4, 3],
            "int4_encoding": "offset nibble; signed code = nibble - 8",
            "int3_storage_rule": "3-bit codes only; Q0.15 scales unchanged; per-matrix code bytes ceil(values*3/8)",
            "traffic_accounting": "one shared layer record plus one top-1 routed expert record per physical layer per token; second loop reuses the loaded layer; record matrix fields, float tensors and alignment padding sum to PI bytes",
            "summary": summary,
            "int4_tensors": tensor_rows,
            "float_tensors": float_rows,
            "expert_matrix_slices": expert_slice_rows,
            "layer_record_breakdown": record_rows,
            "non_streamed_assets": [
                {
                    "asset": name,
                    "bytes_per_token_in_layer_pi_stream": 0,
                    "reason": reason,
                }
                for name, reason in (
                    (
                        "x5_resident.bin",
                        "loaded resident; not part of per-token layer DMA",
                    ),
                    (
                        "z3_head.bin",
                        "resident output projection; not part of per-token layer DMA",
                    ),
                    (
                        "g3_router.bin",
                        "resident router inputs; not part of per-token layer DMA",
                    ),
                    (
                        "engram_kv_fused.bin",
                        "resident Engram projection; not part of per-token layer DMA",
                    ),
                    (
                        "engram_norms.bin",
                        "resident Engram norms; not part of per-token layer DMA",
                    ),
                    (
                        "g3_rows.bin",
                        "SD row path, separate from the measured PI layer stream",
                    ),
                    (
                        "sol11_bank.bin",
                        "SD Engram table path, separate from the measured PI layer stream",
                    ),
                )
            ],
        }
        args.output.mkdir(parents=True, exist_ok=True)
        json_path = args.output / "CENSUS.json"
        md_path = args.output / "CENSUS.md"
        json_path.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
        exact_fraction = (
            "route-dependent"
            if summary["exact_subset_saved_fraction_of_pi"] is None
            else f"{summary['exact_subset_saved_fraction_of_pi']:.6%} of PI"
        )
        lines = [
            "# b-ecz.3 INT3 representability census",
            "",
            f"Build: `{output['build_id']}` at `{build_dir}`; export: `{export_dir}`.",
            f"Source manifest SHA-256: `{output['export_manifest_sha256']}`; build manifest SHA-256: `{output['build_manifest_sha256']}`.",
            "",
            "## Read accounting",
            "",
            "The guest loads each of 10 shared layer records once per token and one top-1 expert record per layer; the second loop reuses the loaded layer. Per-layer PI payload is 980,416 B shared + 495,360 B selected expert = 1,475,776 B. Across 10 layers this is exactly 14,757,760 B/token. Shared matrix bytes below include codes+Q0.15 scales; expert-family rows represent one selected ID slice, while the accompanying slice table records all 10 possible experts. The remaining payload is norm/step float data and alignment.",
            "",
            f"Exact subset: `{summary['exact_subset_saved_bytes_per_token']}` B/token saved ({exact_fraction}); exact shared matrices: `{summary['exact_shared_subset_saved_bytes_per_token']}` B/token; fully exact routed families: `{summary['exact_full_expert_family_saved_bytes_per_token']}` B/token; upper bound including partial exact expert slices: `{summary['exact_subset_upper_bound_saved_bytes_per_token']}` B/token ({summary['exact_subset_upper_bound_fraction_of_pi']:.6%}).",
            f"Scanned {summary['int4_values_scanned']:,} INT4 values; {summary['outside_int3_values']:,} ({summary['outside_int3_fraction']:.4%}) are outside [-4,3]. Fully representable shared matrices: {summary['fully_int3_representable_tensor_count']}; expert slices: {summary['fully_int3_representable_expert_slice_count']}.",
            "",
            "## Streamed INT4 tensors",
            "",
            "| Tensor / routed family | Shape | Reads/token | Bytes/read (codes+scales) | Bytes/token | Out of INT3 | Outside % | Exact INT3? |",
            "|---|---:|---:|---:|---:|---:|---:|:---:|",
        ]
        for row in tensor_rows:
            shape = "×".join(str(x) for x in row["shape"])
            lines.append(
                f"| `{row['name']}` | {shape} | {row['read_count_per_token']} | {row['bytes_per_read']:,} | {row['streamed_bytes_per_token']:,} | {row['outside_int3_values']:,}/{row['values']:,} | {row['outside_int3_fraction']:.4%} | {'yes' if row['fully_int3_representable'] else 'no'} |"
            )
        lines += [
            "",
            "## Routed expert slices",
            "",
            "Each slice is scanned independently; exactly one expert ID is read per layer and token. `reads/token` for an individual ID depends on the router's token histogram; family-level reads are exactly 1/layer/token.",
            "",
            "| Tensor slice | Shape | Bytes/read | Out of INT3 | Outside % | Exact INT3? |",
            "|---|---:|---:|---:|---:|:---:|",
        ]
        for row in expert_slice_rows:
            lines.append(
                f"| `{row['name']}` | {'×'.join(str(x) for x in row['shape'])} | {row['bytes_per_read']:,} | {row['outside_int3_values']:,}/{row['values']:,} | {row['outside_int3_fraction']:.4%} | {'yes' if row['fully_int3_representable'] else 'no'} |"
            )
        lines += [
            "",
            "## Non-INT4 payload in each layer record",
            "",
            f"Norm and step vectors streamed: {summary['float_tensor_bytes_per_token']:,} B/token; record alignment/padding: {summary['alignment_padding_bytes_per_token']:,} B/token. These bytes are not reducible by packing INT4 weights.",
            "",
            "## Lossy clipping/requant sizing (not evaluated)",
            "",
            "No matrix is fully representable as INT3, so exact packing saves 0 B/token. The following whole-matrix plans greedily minimize the number of source codes outside [-4,3] per PI byte saved, then hard-clip those codes; this is a clipping burden, not an accuracy estimate. A new expected-t75 and measured per-token ID/logit-CRC divergence require a separately built lossy candidate and 128-token host replay; neither was generated under the <1% stop rule.",
            "",
        ]
        for plan in lossy_clip_plans.values():
            lines.append(
                f"- {plan['target_pi_reduction_fraction']:.0%}: target {plan['required_saved_bytes_per_token']:,} B/token; selected {plan['selected_matrix_or_routed_family_count']} matrices/families, savings {plan['saved_bytes_per_token']:,} B/token (raw PI ceiling {plan['raw_pi_time_ceiling_ms_per_token']:.2f} ms/token); hard-clip at least {plan['hard_clip_outside_int3_values']:,}/{plan['selected_source_values']:,} selected source values ({plan['hard_clip_fraction_of_selected_values']:.4%}) outside INT3. Reachable by INT3 alone: {'yes' if plan['reachable_by_whole_matrix_int3'] else 'no'}; shortfall {plan['remaining_required_bytes_per_token']:,} B/token. Accuracy cost/token: not measured."
            )
        lines += [
            "",
            "## Census outputs",
            "",
            f"Machine-readable details and build/export integrity checks: [`CENSUS.json`](CENSUS.json). PI service value is priced at {MS_PER_MB} ms per decimal MB; no console, SC64, or card write was performed.",
            "",
        ]
        md_path.write_text("\n".join(lines), encoding="utf-8")
        print(
            json.dumps(
                {"summary": summary, "json": str(json_path), "markdown": str(md_path)},
                indent=2,
            )
        )
        return 0
    except (OSError, KeyError, ValueError, json.JSONDecodeError) as exc:
        print(f"census: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
