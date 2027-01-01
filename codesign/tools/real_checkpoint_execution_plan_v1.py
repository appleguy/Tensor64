#!/usr/bin/env python3
"""Tensor64 checkpoint-exact INT4 packed-tensor work plan, not an end-to-end timing claim.

Read actual N64 .t64f directory records; do not infer layer geometry from parameter
count or re-quantize weights. Pin the published HF model revision and local blob
SHA256. Compute a concrete per-decode-token matrix/slab/PI workload and
conservative transfer-only bounds. CPU, Mamba and RSP stage costs remain UNMAPPED.
Never treat these bounds or historic Ares telemetry as validated decode latency.

The old SmolLM2 T64SMF01 pack is *not* executable by the current T64SMF03 decoder.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pwd0  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "codesign" / "candidates" / "real-checkpoints-v1" / "source_snapshots"
OUT = ROOT / "codesign" / "candidates" / "real-checkpoint-plans-v1"
SMOL_DIR = ROOT / "eval_outputs" / "open_checkpoints" / (
    "smollm2-135m-instruct-12fd25f77366fa6b3b4b768ec3050bf629380bac"
)
SPECS = {
    "falcon-h1-90m": {
        "repo": "tiiuae/Falcon-H1-Tiny-90M-Instruct",
        "snapshot": "tiiuae--Falcon-H1-Tiny-90M-Instruct.json",
        "pack": ROOT / "data" / "falcon-h1-tiny-90m-g64.t64f",
        "expected_magic": "T64FHM01",
        "layer_mats": (
            "mamba.in_proj", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
            "self_attn.o_proj", "mamba.out_proj", "feed_forward.gate_proj",
            "feed_forward.up_proj", "feed_forward.down_proj",
        ),
        "head_pinned_slabs": 7,  # Falcon C T64_FALCON_PIN_SLABS default; requires sufficient RDRAM.
        "decoder": "benchmarks/n64/falcon_decoder.c",
        "unsupported_primitives": [
            "FALCON_MAMBA_CONV_AND_SELECTIVE_SCAN",
            "FALCON_ATTENTION_AND_KV_RUNTIME",
            "FALCON_CPU_G64_AFFINE_EPILOGUE",
            "FALCON_NORMALIZATION_ACTIVATIONS_ROPE_DISPATCH",
        ],
    },
    "smollm2-135m": {
        "repo": "HuggingFaceTB/SmolLM2-135M-Instruct",
        "snapshot": "HuggingFaceTB--SmolLM2-135M-Instruct.json",
        "pack": SMOL_DIR / "smollm2-g64-full.t64f",
        "expected_magic": "T64SMF03",  # Compatibility is deliberately checked and reported, not assumed.
        "layer_mats": (
            "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
            "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj",
        ),
        "head_pinned_slabs": 0,
        "decoder": "benchmarks/n64/smol_decoder.c",
        "original": SMOL_DIR / "model.safetensors",
        "unsupported_primitives": [
            "SMOL_ATTENTION_KV_AND_SOFTMAX",
            "SMOL_CPU_G64_AFFINE_EPILOGUE",
            "SMOL_NORMALIZATION_SWIGLU_ROPE_DISPATCH",
        ],
    },
}

# Console-measured cartridge bus: PWD0, or the old PWD5 rate when a run names it.
PHYSICAL_PI_BYTES_PER_S = 14_763_000 if pwd0.replaying("pwd5") else pwd0.rate()


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(2 << 20), b""):
            h.update(b)
    return h.hexdigest()


def safetensors_shapes(path: Path) -> dict[str, tuple[int, ...]]:
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if n > 20_000_000:
            raise ValueError("invalid safetensors header")
        header = json.loads(f.read(n))
    return {k: tuple(v["shape"]) for k, v in header.items() if "shape" in v}


def load_pack(path: Path, layer_names: tuple[str, ...]) -> dict:
    size = path.stat().st_size
    with path.open("rb") as f:
        h = f.read(256)
        if len(h) != 256:
            raise ValueError("pack header truncated")
        magic = h[:8].decode("ascii")
        version, declared, vocab, hidden, layers, ffn, qheads, kvheads, head_dim, group, max_slab, directory, count = struct.unpack_from(">13I", h, 8)
        if version != 1 or declared != size or group != 64 or layers <= 0 or hidden <= 0:
            raise ValueError("invalid pack geometry, total, version, or group")
        if count != 1 + layers * len(layer_names) or directory + count * 32 > size:
            raise ValueError("pack tensor count / directory invalid")
        f.seek(directory)
        names = ["model.embed_tokens.weight"] + [
            f"model.layers.{L}.{role}.weight" for L in range(layers) for role in layer_names
        ]
        tensors = []
        last_end = -1
        for i, name in enumerate(names):
            raw = f.read(32)
            if len(raw) != 32:
                raise ValueError("truncated tensor directory")
            rows, cols, slab_rows, slab_count, offset, slab_bytes, code_bytes, true_rows = struct.unpack(">8I", raw)
            if true_rows == 0:  # old Smol packs leave true_rows unpopulated
                true_rows = rows
            if not (rows and cols and slab_rows and slab_count and rows % slab_rows == 0
                    and slab_rows * slab_count == rows and true_rows <= rows
                    and rows % 32 == 0 and cols % group == 0):
                raise ValueError("invalid matrix shape or padded rows: " + name)
            if code_bytes != slab_rows * cols // 2 or slab_bytes != slab_rows * cols * 9 // 16:
                raise ValueError("invalid INT4 G64 slab byte contract: " + name)
            if offset < directory + count * 32 or offset < last_end or offset + slab_bytes * slab_count > size:
                raise ValueError("overlapping or out-of-bounds tensor directory: " + name)
            last_end = offset + slab_bytes * slab_count
            tensors.append({
                "name": name, "rows": rows, "true_rows": true_rows, "cols": cols,
                "slab_rows": slab_rows, "slab_count": slab_count,
                "offset": offset, "slab_bytes": slab_bytes,
                "packed_weight_bytes": slab_bytes * slab_count,
                "logical_mac": true_rows * cols,
                "padded_mac": rows * cols,
            })
        if last_end != size:
            raise ValueError("tensor payload does not end at declared pack size")
    return {
        "magic": magic, "bytes": size,
        "vocab": vocab, "hidden": hidden, "layers": layers, "ffn": ffn,
        "query_heads": qheads, "kv_heads": kvheads, "head_dim": head_dim,
        "group": group, "tensor_count": count, "tensors": tensors,
        "initialization_bytes_before_first_tensor": tensors[0]["offset"],
    }


def build_plan(key: str, spec: dict) -> dict:
    snap = json.loads((SOURCE / spec["snapshot"]).read_text())
    pack = load_pack(spec["pack"], spec["layer_mats"])
    cfg = snap["config"]
    if (pack["layers"] != cfg["num_hidden_layers"] or pack["hidden"] != cfg["hidden_size"]
            or pack["vocab"] != cfg["vocab_size"] or pack["group"] != 64):
        raise ValueError("packed checkpoint contradicts pinned HF config")
    if key == "smollm2-135m":
        original = safetensors_shapes(spec["original"])
        total = sum(__import__("math").prod(v) for v in original.values())
        if total != snap["parameters_from_checkpoint_safetensors"]:
            raise ValueError("original checkpoint parameter count mismatch")
        for tensor in pack["tensors"]:
            shape = original.get(tensor["name"])
            if shape != (tensor["true_rows"], tensor["cols"]):
                raise ValueError(f"source-tensor mismatch: {tensor['name']}: {shape}")
    tensor = pack["tensors"]
    head = tensor[0]
    body = tensor[1:]
    body_bytes = sum(x["packed_weight_bytes"] for x in body)
    head_bytes = head["packed_weight_bytes"]
    pin = spec["head_pinned_slabs"]
    pinned_head_bytes = pin * head["slab_bytes"]
    if pin >= head["slab_count"]:
        raise ValueError("pinned head slab count exceeds head shape")
    input_groups = head["cols"] // 64
    embed_fetch_upper_bytes = input_groups * (4 + 256)  # one code-block + scale/bias per group
    streamed_bytes = body_bytes + head_bytes - pinned_head_bytes
    macs_body = sum(x["logical_mac"] for x in body)
    macs_head = head["logical_mac"]
    ready = pack["magic"] == spec["expected_magic"]
    faults = [] if ready else [f"pack_format_incompatible: found {pack['magic']}, decoder expects {spec['expected_magic']}"]
    # SummerCart64 flat 64 MiB window and packed file are distinct from total RDRAM residency.
    if pack["bytes"] > 64 << 20:
        faults.append("pack_exceeds_64MiB_flat_ROM_window: requires banked/alternate transport validation")
    return {
        "schema": "tensor64-real-checkpoint-execution-plan-v1",
        "evidence_kind": "SOURCE_DERIVED_GEOMETRY_PLUS_ANALYTIC_PHYSICAL_PI_FLOOR",
        "full_decoder_timing_calibrated": False, "heldout_physical_scored": False,
        "key": key, "model": snap["repo"], "revision": snap["revision"],
        "model_source": snap["source"], "checkpoint_parameters": snap["parameters_from_checkpoint_safetensors"],
        "checkpoint_config_sha256": hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest(),
        "pack_sha256": digest(spec["pack"]), "pack_format": pack["magic"],
        "pack_bytes": pack["bytes"], "decoder_source": spec["decoder"],
        "decoder_expected_format": spec["expected_magic"],
        "decoder_pack_compatible": ready, "deployment_blockers": faults,
        "real_safetensors_source_check": "all packed matrix shapes independently matched" if key == "smollm2-135m" else "Falcon pack exporter directory + published geometry; BF16 tensor-by-tensor not independently available",
        "geometry": {k: pack[k] for k in ("vocab", "hidden", "layers", "ffn", "query_heads", "kv_heads", "head_dim")},
        "actual_packed_tensors": len(tensor),
        "per_token_matmul_invocations": len(tensor),  # head once, each remaining matrix once
        "per_token_matrix_slabs": head["slab_count"] + sum(x["slab_count"] for x in body),
        "per_token_mac_logical": macs_body + macs_head,
        "per_token_mac_padded": sum(x["padded_mac"] for x in tensor),
        "streaming_schedule": {
            "policy": "one full decode step, all layer matrices streamed once, tied head once",
            "body_weight_bytes": body_bytes,
            "head_weight_bytes": head_bytes,
            "head_pinned_slabs": pin,
            "head_pinned_bytes": pinned_head_bytes,
            "total_full_stream_bytes": body_bytes + head_bytes,
            "total_stream_bytes_excluding_pin": streamed_bytes,
            "embedding_row_fetch_upper_bytes": embed_fetch_upper_bytes,
            "note": "head/embedding slab cache hit may reduce row fetch, but 4B and 256B per group bounds the described C implementation",
        },
        "pi_only_hardware_analytic": {
            "rate_bytes_per_second": PHYSICAL_PI_BYTES_PER_S,
            "full_stream_seconds": round((body_bytes + head_bytes) / PHYSICAL_PI_BYTES_PER_S, 4),
            "pinned_head_scenario_seconds": round(streamed_bytes / PHYSICAL_PI_BYTES_PER_S, 4),
            "label": "ANALYTIC BYTES/RATE, not physical full-model decode or scheduler prediction",
        },
        "known_unmapped_stage_types": spec["unsupported_primitives"],
        "tensor_directory": [{k: x[k] for k in ("name", "true_rows", "rows", "cols", "slab_count", "slab_bytes", "packed_weight_bytes", "logical_mac")} for x in tensor],
    }


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--output", type=Path, default=OUT)
    opt = a.parse_args()
    opt.output.mkdir(parents=True, exist_ok=True)
    outputs = []
    for key, spec in SPECS.items():
        p = build_plan(key, spec)
        (opt.output / (key + ".json")).write_text(json.dumps(p, indent=2, sort_keys=True) + "\n")
        outputs.append(p)
    readme = [
        "# Real published checkpoint: directory-grounded Tensor64 execution plans",
        "",
        "No synthetic model was used. Both plans parse the actual packed checkpoint directory;",
        "SmolLM2 packed matrix shapes are additionally checked against the original BF16 safetensors.",
        "Numbers are PHYSICAL PI-measurement-based ANALYTIC transfer **floors**, not end-to-end latency estimates.",
        "Uncalibrated CPU, Mamba, attention and launch scheduling costs are intentionally left unmapped.",
        "",
        "| Model | Packed MiB | Matrices | Full weights/token MiB | Pinned head scenario MiB | PI full/pinned seconds | Decoder compatible |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for p in outputs:
        s = p["streaming_schedule"]; pi = p["pi_only_hardware_analytic"]
        readme.append(f"| {p['model']} | {p['pack_bytes']/(1<<20):.2f} | {p['actual_packed_tensors']} "
                      f"| {s['total_full_stream_bytes']/(1<<20):.2f} | {s['total_stream_bytes_excluding_pin']/(1<<20):.2f} "
                      f"| {pi['full_stream_seconds']:.3f}/{pi['pinned_head_scenario_seconds']:.3f} "
                      f"| {'yes' if p['decoder_pack_compatible'] else 'NO, format mismatch'} |")
    readme += [
        "", "## Unmapped stages / next validation", "",
        "1. Implement CPU/Mamba/attention stage probes matched to actual Falcon shapes; leave those stages UNKNOWN until measured.",
        "2. Generate T64SMF03 pack from the pinned real SmolLM2 quant checkpoint; current T64SMF01 file is incompatible.",
        "3. Acquire a full physical-console run with exclusive SC64 lock; freeze predicted intervals before capturing hardware.",
        "4. Score PI, RSP and CPU stages separately. Keep held-out comparisons independent of calibration and emulator.",
        "",
    ]
    (opt.output / "README.md").write_text("\n".join(readme))
    for p in outputs:
        print(p["key"], "pack", p["pack_format"], "compatible", p["decoder_pack_compatible"],
              "tensors", p["actual_packed_tensors"],
              "streamed bytes", p["streaming_schedule"]["total_stream_bytes_excluding_pin"],
              "PI-only", p["pi_only_hardware_analytic"]["pinned_head_scenario_seconds"], "seconds")


if __name__ == "__main__":
    main()
