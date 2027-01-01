#!/usr/bin/env python3
"""Source-bound, per-tensor PI-byte ledger for the trained G3 SFT-A bank.

No model or simulator is run. Every matrix includes exact ROM alignment and
INT4 scales. For experts the actual index depends on routing: one of ten
equally sized records is transferred, never the whole bank.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import re
import struct
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from benchmarks.n64.g3_champ16k_runtime_v1.resident_tail_manifest import describe_group
from benchmarks.n64.g3_champ16k_runtime_v1 import stage_resident_prefix as resident
from codesign import pwd0

PI_MB_S = 19.2 if pwd0.replaying("pwd4") else pwd0.rate() / 1e6
TICKS_PER_SEC = 46875000
ROM_LABELS = ("attn_q", "attn_k", "attn_v", "attn_o", "shared_gate", "shared_up", "shared_down")
EXPERT_NAMES = ("expert_gate", "expert_up", "expert_down")
EXPERT_ROWS_COLS = ((640, 512), (640, 512), (512, 640))
EXPERT_BYTES = 495360
SHARED_BYTES = 883328
LAYER_BYTES = SHARED_BYTES + EXPERT_BYTES


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def align64(n):
    return (n + 63) & ~63


def expert_matrices(base):
    pos = 0
    out = []
    for name, (rows, cols) in zip(EXPERT_NAMES, EXPERT_ROWS_COLS):
        pos = align64(pos)
        off = pos
        pos += rows * cols // 2
        pos = align64(pos)
        scales = pos
        pos += (rows // 8) * ((cols + 63) // 64) * 2
        pos = align64(pos)
        out.append((name, base + off, pos - off, base + scales))
    if pos != EXPERT_BYTES:
        raise ValueError(f"expert matrix sum changed: {pos}")
    return out


def ledger(build, telemetry=None, baseline_ms=None, pi_mb_s=PI_MB_S):
    manifest = json.loads((build / "manifest.json").read_text())
    if manifest["groups"] != 5 or manifest["loads_per_step"] != 10:
        raise ValueError("unsupported build groups/loads")
    if manifest["geometry"]["layer_bytes_sum_per_token"] != 10 * LAYER_BYTES:
        raise ValueError("unexpected layer geometry")
    if pi_mb_s <= 0:
        raise ValueError("PI transfer rate must be positive")

    rows = []
    sources = []
    for group in range(5):
        filename = f"x5v6_core_{group}.bin"
        source = build / "build" / "obj" / "fsroot" / filename
        blob = source.read_bytes()
        meta = manifest["asset_layout"][filename]
        if len(blob) != meta["bytes"]:
            raise ValueError(f"{filename}: file size differs from ROM manifest")
        desc = describe_group(blob, group)
        sources.append({"name": filename, "bytes": len(blob), "sha256": digest(blob),
                        "rom_offset": meta["rom_offset"]})
        for local, layer in enumerate(desc["layers"]):
            global_layer = 2 * group + local
            hdr_shared, hdr_len, hdr_expert, hdr_expert_len = struct.unpack_from(
                ">IIII", blob, 16 + local * 16)
            if (hdr_shared != layer["shared_offset"] or hdr_len != SHARED_BYTES
                    or hdr_expert_len != EXPERT_BYTES or hdr_expert != hdr_shared + SHARED_BYTES):
                raise ValueError(f"{filename} layer {local}: shared/expert ABI drift")
            for i, matrix in enumerate(layer["matrices"]):
                length = matrix["bytes"]
                offset = matrix["offset"]
                saved = length if global_layer < resident.PREFIX_LAYERS and i < 4 else 0
                rows.append(dict(layer=global_layer, group=group, tensor=ROM_LABELS[i],
                                 category="shared_matrix", source=filename, offset=offset,
                                 rom_offset_base=meta["rom_offset"] + offset,
                                 expert_stride=0, bytes=length, saved=saved, remaining=length - saved,
                                 selection="always", sha256=matrix["sha256"]))
            for vector in layer["vectors"]:
                length = vector["bytes"]
                offset = vector["offset"]
                saved = length if global_layer < resident.TAIL_LAYERS else 0
                rows.append(dict(layer=global_layer, group=group, tensor=vector["name"],
                                 category="norm_or_step", source=filename, offset=offset,
                                 rom_offset_base=meta["rom_offset"] + offset,
                                 expert_stride=0, bytes=length, saved=saved, remaining=length - saved,
                                 selection="always", sha256=vector["sha256"]))
            expert_total = 0
            for name, offset, length, scales in expert_matrices(hdr_expert):
                expert_total += length
                if offset + 9 * EXPERT_BYTES + length > len(blob):
                    raise ValueError(f"{filename}: expert bank truncated")
                rows.append(dict(layer=global_layer, group=group, tensor=name,
                                 category="routed_expert_matrix", source=filename, offset=offset,
                                 rom_offset_base=meta["rom_offset"] + offset,
                                 expert_stride=EXPERT_BYTES, bytes=length, saved=0,
                                 remaining=length, selection="one_of_ten_route_selected",
                                 sha256="route-dependent"))
            if expert_total != EXPERT_BYTES:
                raise ValueError(f"{filename}: bad expert tensor sum")
            each = sum(x["bytes"] for x in rows if x["layer"] == global_layer)
            if each != LAYER_BYTES:
                raise ValueError(f"layer {global_layer}: tensor sum {each} != {LAYER_BYTES}")
    theoretical = sum(x["bytes"] for x in rows)
    saved = sum(x["saved"] for x in rows)
    if theoretical != manifest["geometry"]["layer_bytes_sum_per_token"]:
        raise ValueError("per-tensor ledger does not sum to build geometry")
    if saved != resident.TOTAL_BYTES:
        raise ValueError("resident plan does not match staged C implementation")
    physical = None
    if telemetry:
        text = telemetry.read_text()
        match = re.search(r"T64BENCH,G3_PROFILE_IO,tokens=(\d+),pi_bytes=(\d+),"
                          r"pi_wait_ticks=(\d+),pi_window_ticks=(\d+),ticks_per_sec=(\d+)", text)
        if not match:
            raise ValueError("missing physical G3_PROFILE_IO")
        tokens, pi_bytes, pi_wait, pi_window, hz = (int(x) for x in match.groups())
        if tokens <= 0 or hz != TICKS_PER_SEC:
            raise ValueError("unrecognized physical tick source")
        physical = {"tokens": tokens, "pi_bytes_total": pi_bytes,
                    "pi_bytes_per_token": pi_bytes / tokens,
                    "pi_window_ms_per_token": pi_window * 1000 / (tokens * hz),
                    "pi_wait_ms_per_token": pi_wait * 1000 / (tokens * hz),
                    "nominal_minus_measured_bytes_per_token": theoretical - pi_bytes / tokens,
                    "scope": "stream.pi_bytes, credited when issued; not an all-cartridge-bus counter"}
    pi_ms = saved * 1000 / (pi_mb_s * 1_000_000)
    out = {"schema": "tensor64-pi-per-tensor-v1", "source_rom_sha256": manifest["rom_sha256"],
           "source_elf_sha256": manifest["elf_sha256"], "sources": sources,
           "groups": 5, "layers": 10, "expert_count": 10, "routed_experts_loaded_per_layer": 1,
           "per_token": {"shared_matrices_and_tail_bytes": sum(x["bytes"] for x in rows if x["category"] != "routed_expert_matrix"),
                         "selected_expert_bytes": sum(x["bytes"] for x in rows if x["category"] == "routed_expert_matrix"),
                         "weight_pi_bytes_baseline": theoretical, "weight_pi_bytes_with_residency": theoretical - saved,
                         "weight_pi_bytes_saved": saved, "resident_bytes": resident.TOTAL_BYTES,
                         "pi_transfer_ms_saved_ideal": pi_ms,
                         "predicted_ms_per_token_ideal": baseline_ms - pi_ms if baseline_ms is not None else None},
           "auxiliary_not_in_weight_pi_counter": [
               {"name": "token embedding row", "bytes_max_per_token": 272, "note": "one INT4 embedding row, subject to row-cache hits"},
               {"name": "SD Engram sectors", "bytes_per_token": 8 * 512, "note": "8 SD reads, separately serviced; not stream.pi_bytes"},
               {"name": "router/head/fused Engram weights", "bytes_per_token": 0, "note": "one-time resident startup assets"}],
           "physical": physical, "tensor_rows": rows}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--build", type=Path, required=True, help="reference g5l2 build (manifest + fsroot)")
    ap.add_argument("--physical-telemetry", type=Path)
    ap.add_argument("--baseline-ms", type=float, default=783.79)
    ap.add_argument("--pi-mb-s", type=float, default=PI_MB_S, help="decimal MB/s measured on physical console")
    ap.add_argument("--output", type=Path, required=True, help="output directory, saved JSON + CSV")
    args = ap.parse_args()
    report = ledger(args.build, args.physical_telemetry, args.baseline_ms, args.pi_mb_s)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "g5l2_sft_a_ledger.json").write_text(json.dumps(report, indent=2) + "\n")
    with (args.output / "g5l2_sft_a_tensors.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(report["tensor_rows"][0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(report["tensor_rows"])
    print(json.dumps({"source_rom_sha256": report["source_rom_sha256"],
                      "per_token": report["per_token"], "physical": report["physical"],
                      "row_count": len(report["tensor_rows"])}, indent=2))


if __name__ == "__main__":
    main()
