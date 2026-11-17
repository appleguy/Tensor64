#!/usr/bin/env python3
"""Audit per-token PI bytes from one built G3 ROM and its packed group assets."""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
MAGIC = b"T64MOE01"
ALIGN = 64
STRICT_LIMIT = 7_597_480
BASELINE_HIGH_WATER = 6_939_952


def align(value: int) -> int:
    return (value + ALIGN - 1) // ALIGN * ALIGN


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def group_records(blob: bytes, experts: int, path: Path) -> list[dict[str, int]]:
    require(blob[:8] == MAGIC, f"{path}: wrong group magic")
    version, count = struct.unpack_from(">II", blob, 8)
    require((version, count) == (2, experts), f"{path}: version/count {(version, count)}")
    records = []
    for layer in range(2):
        shared_off, shared_bytes, expert_off, expert_bytes = struct.unpack_from(">IIII", blob, 16 + 16 * layer)
        require((shared_off | shared_bytes | expert_off | expert_bytes) % ALIGN == 0,
                f"{path}: unaligned directory for layer {layer}")
        require(shared_off >= 64 and expert_off == shared_off + shared_bytes,
                f"{path}: invalid shared/expert order for layer {layer}")
        require(expert_off + experts * expert_bytes <= len(blob),
                f"{path}: expert bank exceeds file for layer {layer}")
        records.append({"shared_off": shared_off, "shared_bytes": shared_bytes,
                        "expert_off": expert_off, "expert_bytes": expert_bytes})
    require(records[1]["shared_off"] >= records[0]["expert_off"] + experts * records[0]["expert_bytes"],
            f"{path}: layer records overlap")
    require(records[-1]["expert_off"] + experts * records[-1]["expert_bytes"] == len(blob),
            f"{path}: unexpected trailing bytes")
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    build = args.build.absolute()
    out_dir = args.output_dir.absolute()
    manifest_path = build / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    geometry = manifest["geometry"]
    layout = manifest["ffn_data_layout"]
    arrays = layout["arrays"]
    groups = int(manifest["groups"])
    layers_per_group = int(manifest["layers_per_group"])
    experts = int(manifest["moe_e"])
    top_k = int(manifest["moe_top_k"])
    loops = int(manifest["loops_per_group"])
    cpu_off = int(layout["cpu_data_offset"])
    dims = next((int(flag.split("=", 1)[1]) for flag in manifest["build_flags"]
                 if flag.startswith("-DE_D_CFG=")), None)
    require(groups == 5 and layers_per_group == 2 and top_k == 1,
            f"unexpected model schedule: groups={groups}, layers/group={layers_per_group}, top_k={top_k}")
    require(dims is not None and loops == 2, f"missing D/loop dimensions: D={dims}, loops={loops}")
    require(int(geometry["cpu_read_offset"]) == cpu_off, "manifest CPU offsets disagree")
    require(int(geometry["layer_bytes_sum_per_token"]) == sum(geometry["layer_bytes"]),
            "manifest per-token layer-byte sum is inconsistent")

    shared_tensor_layout: list[dict[str, int | str]] = []
    for name, value in sorted(arrays.items(), key=lambda item: int(item[1]["codes_offset"])):
        code_off = int(value["codes_offset"])
        code_bytes = int(value["codes_bytes"])
        scale_off = int(value["scales_offset"])
        scale_bytes = int(value["scales_bytes"])
        require(scale_off == align(code_off + code_bytes), f"{name}: code/scale offset mismatch")
        shared_tensor_layout.append({"name": name, "code_offset": code_off, "code_bytes": code_bytes,
                                     "scale_offset": scale_off, "scale_bytes": scale_bytes})
    for index, tensor in enumerate(shared_tensor_layout):
        end = (int(shared_tensor_layout[index + 1]["code_offset"])
               if index + 1 < len(shared_tensor_layout) else cpu_off)
        require(end == align(int(tensor["scale_offset"]) + int(tensor["scale_bytes"])),
                f"{tensor['name']}: manifest tensor boundary mismatch")
        tensor["dma_span_bytes"] = end - int(tensor["code_offset"])

    expert_width = int(manifest["moe_expert"])
    expert_shapes = [("moe_wg", expert_width, dims), ("moe_wu", expert_width, dims),
                     ("moe_wd", dims, expert_width)]
    expert_layout: list[dict[str, int | str]] = []
    offset = 0
    for name, rows, cols in expert_shapes:
        code_bytes = rows * cols // 2
        scale_bytes = (rows // 8) * ((cols + 63) // 64) * 2
        record_offset = offset
        scale_off = align(offset + code_bytes)
        end = align(scale_off + scale_bytes)
        expert_layout.append({"name": name, "code_bytes": code_bytes, "scale_bytes": scale_bytes,
                              "dma_span_bytes": end - offset, "record_offset": record_offset})
        offset = end

    layer_rows: list[dict[str, Any]] = []
    tensor_totals: dict[str, dict[str, int]] = defaultdict(lambda: {"loads_per_token": 0,
                                                                     "payload_bytes_per_token": 0,
                                                                     "dma_bytes_per_token": 0})
    group_totals: dict[int, int] = defaultdict(int)
    transfer_count = 0
    for group in range(groups):
        path = build / "build/obj/fsroot" / f"x5v6_core_{group}.bin"
        blob = path.read_bytes()
        expected_asset = manifest["asset_layout"][path.name]
        require(len(blob) == int(expected_asset["bytes"]), f"{path}: asset length mismatch")
        records = group_records(blob, experts, path)
        for local, record in enumerate(records):
            global_layer = group * layers_per_group + local
            shared_bytes = record["shared_bytes"]
            expert_bytes = record["expert_bytes"]
            expected_shared = cpu_off + 2 * dims * 4 + loops * dims * 4
            require(shared_bytes == align(expected_shared),
                    f"g{group}l{local}: shared {shared_bytes} != tensor layout {align(expected_shared)}")
            require(offset == expert_bytes, f"expert tensor layout {offset} != packed record {expert_bytes}")
            tensor_rows = []
            for tensor in shared_tensor_layout:
                name = str(tensor["name"])
                payload = int(tensor["code_bytes"]) + int(tensor["scale_bytes"])
                span = int(tensor["dma_span_bytes"])
                tensor_rows.append({"tensor": name, "class": "shared", "loads_per_token": 1,
                                    "payload_bytes_per_load": payload, "dma_bytes_per_load": span,
                                    "record_offset": int(tensor["code_offset"])})
                totals = tensor_totals[name]
                totals["loads_per_token"] += 1
                totals["payload_bytes_per_token"] += payload
                totals["dma_bytes_per_token"] += span
            norm_bytes = dims * 4
            tail_items = [("attn_norm", norm_bytes), ("ffn_norm", norm_bytes),
                          ("step_embed", loops * dims * 4)]
            tail_start = cpu_off
            for name, payload in tail_items:
                span = align(payload)
                tensor_rows.append({"tensor": name, "class": "shared_cpu_tail", "loads_per_token": 1,
                                    "payload_bytes_per_load": payload, "dma_bytes_per_load": span,
                                    "record_offset": tail_start})
                tail_start += span
                totals = tensor_totals[name]
                totals["loads_per_token"] += 1
                totals["payload_bytes_per_token"] += payload
                totals["dma_bytes_per_token"] += span
            require(tail_start == shared_bytes, f"g{group}l{local}: CPU tail ends at {tail_start}, record={shared_bytes}")
            for tensor in expert_layout:
                name = str(tensor["name"])
                payload = int(tensor["code_bytes"]) + int(tensor["scale_bytes"])
                span = int(tensor["dma_span_bytes"])
                tensor_rows.append({"tensor": name, "class": "routed_expert", "loads_per_token": top_k,
                                    "payload_bytes_per_load": payload, "dma_bytes_per_load": span,
                                    "record_offset": int(tensor["record_offset"])})
                totals = tensor_totals[name]
                totals["loads_per_token"] += top_k
                totals["payload_bytes_per_token"] += top_k * payload
                totals["dma_bytes_per_token"] += top_k * span
            layer_bytes = shared_bytes + top_k * expert_bytes
            expected_layer = int(geometry["layer_bytes"][global_layer])
            require(layer_bytes == expected_layer,
                    f"g{group}l{local}: observed PI bytes {layer_bytes} != build geometry {expected_layer}")
            transfer_count += 1 + top_k
            group_totals[group] += layer_bytes
            layer_rows.append({"group": group, "local_layer": local, "global_layer": global_layer,
                               "shared_record_bytes_per_token": shared_bytes,
                               "routed_expert_record_bytes_per_load": expert_bytes,
                               "expert_loads_per_token": top_k,
                               "pi_bytes_per_token": layer_bytes,
                               "tensor_transfers": tensor_rows})

    total = sum(group_totals.values())
    require(total == int(geometry["layer_bytes_sum_per_token"]),
            f"census total {total} != manifest total {geometry['layer_bytes_sum_per_token']}")
    require(total == 14_757_760, f"census does not match requested real-build baseline: {total}")
    output = {
        "schema": "tensor64-g3-pi-byte-census-v1",
        "provenance": {"build_id": manifest["rom_build_id"], "build_dir": str(build),
                       "rom_sha256": sha256(build / manifest["rom_file"]),
                       "manifest_sha256": sha256(manifest_path),
                       "group_asset_sha256": {f"x5v6_core_{g}.bin": sha256(
                           build / "build/obj/fsroot" / f"x5v6_core_{g}.bin") for g in range(groups)}},
        "schedule": {"groups": groups, "layers_per_group": layers_per_group,
                     "loops_per_group": loops, "expert_count": experts, "top_k": top_k,
                     "expert_slots": 2, "dma_policy": "one shared-record DMA and one routed-expert DMA per layer/token; pass 1 reuses pass-0 residency"},
        "accounting": {"pi_bytes_per_token": total, "transfer_count_per_token": transfer_count,
                       "shared_and_expert_padding_included": True,
                       "PI headers_or_idle_bursts_included": False,
                       "strict_rdram_limit_bytes": STRICT_LIMIT,
                       "baseline_sampled_high_water_bytes": BASELINE_HIGH_WATER,
                       "baseline_sampled_headroom_bytes": STRICT_LIMIT - BASELINE_HIGH_WATER},
        "groups": [{"group": group, "pi_bytes_per_token": group_totals[group],
                    "layers": [row for row in layer_rows if row["group"] == group]} for group in range(groups)],
        "tensor_totals": [{"tensor": name, **values} for name, values in sorted(tensor_totals.items())],
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "CENSUS.json"
    md_path = out_dir / "CENSUS.md"
    json_path.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    lines = ["# G3 PI-byte census", "", f"Build: `{manifest['rom_build_id']}`",
             f"ROM SHA-256: `{output['provenance']['rom_sha256']}`",
             f"Input: `{build}` (5 groups, 2 layers/group, expert slots 2)",
             "", "Counts are source-record DMA bytes from the built core assets: one shared record plus one routed expert per physical layer per generated token. Pass 1 reuses the pass-0 layer/expert and adds no PI payload. Tensor spans include their 64-byte record alignment; CPU norms and step embeddings are itemized separately.",
             "", f"Total: **{total:,} B/token** in **{transfer_count}** transfers; expected geometry: **{int(geometry['layer_bytes_sum_per_token']):,} B/token**.",
             "", "## Per-group bytes/token", "", "| Group | Bytes/token |", "|---:|---:|"]
    lines += [f"| {group} | {group_totals[group]:,} |" for group in range(groups)]
    lines += ["", "## Per-tensor bytes/token", "", "| Tensor | Loads/token | Payload B/token | PI span B/token |",
              "|---|---:|---:|---:|"]
    lines += [f"| {row['tensor']} | {row['loads_per_token']} | {row['payload_bytes_per_token']:,} | {row['dma_bytes_per_token']:,} |"
              for row in output["tensor_totals"]]
    lines += ["", "## Per-group/layer transfer totals", "", "| Group | Layer | Shared B | Routed expert B | Total PI B/token |",
              "|---:|---:|---:|---:|---:|"]
    lines += [f"| {row['group']} | {row['local_layer']} | {row['shared_record_bytes_per_token']:,} | "
              f"{row['routed_expert_record_bytes_per_load']:,} | {row['pi_bytes_per_token']:,} |"
              for row in layer_rows]
    lines += ["", "## Per-group/layer/tensor bytes/token", "",
              "Every listed tensor is streamed once per selected layer; expert entries are scaled by top-k.",
              "| Group | Layer | Tensor | Class | Loads/token | Payload B/token | PI span B/token |",
              "|---:|---:|---|---|---:|---:|---:|"]
    for row in layer_rows:
        for item in row["tensor_transfers"]:
            loads = int(item["loads_per_token"])
            lines.append(f"| {row['group']} | {row['local_layer']} | {item['tensor']} | {item['class']} | {loads} | "
                         f"{loads * int(item['payload_bytes_per_load']):,} | "
                         f"{loads * int(item['dma_bytes_per_load']):,} |")
    lines += ["", "## Accounting limits", "",
              "- Exact transfer sizes are read from each real packed group's directory; tensor ranges are checked against its manifest layout and shared/expert record sizes.",
              "- Output bytes are the payload transferred for model weights/norm/step tensors, including internal alignment padding; request setup, row-input traffic, PI idle, and cache-line effects are not included.",
              f"- Reference strict RDRAM headroom: {STRICT_LIMIT:,} - {BASELINE_HIGH_WATER:,} = {STRICT_LIMIT - BASELINE_HIGH_WATER:,} B.",
              ""]
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"PASS: {total} B/token; {transfer_count} transfers; wrote {md_path} and {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
