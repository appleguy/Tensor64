#!/usr/bin/env python3
"""Pinned real safetensors-header architecture and PI roofline, not full simulation.

Fetch only the binary safetensors header using Range requests; never download
weights or substitute a synthetic model. Offline runs use checked-in headers.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import re
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pwd0  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "codesign/candidates/real-checkpoints-v1/source_snapshots"
DEST = ROOT / "codesign/candidates/real-checkpoint-plans-v1"
MODELS = {
    "ibm-granite-4h-350m": "ibm-granite--granite-4.0-h-350m.json",
    "liquid-lfm25-230m": "LiquidAI--LFM2.5-230M.json",
    "mamba-130m": "state-spaces--mamba-130m-hf.json",
}
PI_BPS = 14_763_000 if pwd0.replaying("pwd5") else pwd0.rate()  # decimal bytes/sec
HOT_KV_TOKENS = 256


def ranged(url: str, start: int, end: int) -> tuple[bytes, int]:
    req = urllib.request.Request(url, headers={
        "Range": f"bytes={start}-{end}", "User-Agent": "Tensor64-header-only/1.0"})
    with urllib.request.urlopen(req, timeout=25) as r:
        data, cr, code = r.read(), r.headers.get("Content-Range", ""), r.status
    match = re.fullmatch(rf"bytes {start}-{end}/(\d+)", cr)
    if code != 206 or not match or len(data) != end - start + 1:
        raise ValueError("non-exact range response: " + cr)
    return data, int(match.group(1))


def acquire_header(source: dict) -> dict:
    url = f"https://huggingface.co/{source['repo']}/resolve/{source['revision']}/model.safetensors"
    first, total = ranged(url, 0, 7)
    n = int.from_bytes(first, "little")
    if not 0 < n < 5_000_000: raise ValueError("unreasonable safetensors header")
    header, again = ranged(url, 8, n + 7)
    if again != total: raise ValueError("remote artifact changed")
    raw = json.loads(header)
    entries = []
    for name, v in sorted(raw.items()):
        if name == "__metadata__": continue
        shape, dtype, (lo, hi) = v["shape"], v["dtype"], v["data_offsets"]
        if not shape or any(x <= 0 for x in shape) or dtype not in ("BF16", "F16", "F32"):
            raise ValueError("bad dtype or shape: " + name)
        count = math.prod(shape)
        if hi - lo != count * (4 if dtype == "F32" else 2):
            raise ValueError("safetensors offset mismatch: " + name)
        entries.append({"name": name, "shape": shape, "dtype": dtype,
                        "parameters": count, "data_offsets": [lo, hi]})
    offset = 0
    for e in sorted(entries, key=lambda v: v["data_offsets"][0]):
        if e["data_offsets"][0] != offset: raise ValueError("tensor data gap or overlap")
        offset = e["data_offsets"][1]
    if 8 + n + offset != total: raise ValueError("bad file boundary")
    params = sum(x["parameters"] for x in entries)
    if params != source["parameters_from_checkpoint_safetensors"]:
        raise ValueError("checkpoint tensor count contradicts pin")
    return {"url": url, "revision": source["revision"], "checkpoint_bytes": total,
            "header_bytes": n, "header_sha256": hashlib.sha256(header).hexdigest(),
            "parameter_count": params, "tensor_count": len(entries), "tensors": entries}


def group64_matrix_bytes(shape: list[int]) -> int:
    rows, cols = shape
    return rows * math.ceil(cols / 64) * 36  # INT4 32B + bf16 scale and bias 4B per row-group


def plan(source: dict, header: dict) -> dict:
    cfg = source["config"]
    kind = cfg["model_type"]
    tensors = header["tensors"]
    counts = cfg.get("num_hidden_layers", cfg.get("n_layer"))
    types = cfg.get("layer_types") or ["mamba"] * counts
    if len(types) != counts: raise ValueError("invalid layer schedule")
    tally = collections.Counter(types)
    embeddings = [x for x in tensors if x["name"].endswith(("embed_tokens.weight", "embeddings.weight"))]
    if len(embeddings) != 1: raise ValueError("expected one embedding table")
    emb = embeddings[0]
    if emb["shape"] != [cfg["vocab_size"], cfg["hidden_size"]]:
        raise ValueError("embedding/source config mismatch")
    tied = cfg.get("tie_word_embeddings", cfg.get("tie_embedding", True))
    distinct = [x for x in tensors if x["name"].endswith("lm_head.weight")]
    if tied and distinct: raise ValueError("unexpected head for tied model")
    head = emb if tied else distinct[0] if len(distinct) == 1 else None
    if head is None: raise ValueError("no output projection")
    body = [x for x in tensors if x is not emb and x is not head]
    # A_log is a fixed SSM transition parameter, including Mamba1's 2D
    # [d_inner, state_size] table. It is not a GEMV projection per token.
    is_projection = lambda x: len(x["shape"]) == 2 and not x["name"].endswith(".A_log")
    mats = [x for x in body if is_projection(x)]
    extra = [x for x in body if not is_projection(x)]
    # Matrix exact geometry from published checkpoint; hypothetical INT4 G64 conversion.
    mat_bytes = sum(group64_matrix_bytes(x["shape"]) for x in mats)
    head_bytes = group64_matrix_bytes(head["shape"])
    pi_bytes = mat_bytes + head_bytes
    malformed_g64 = [x["name"] for x in mats + [head] if x["shape"][1] % 64]
    # Resident state estimates assume BF16; no compaction admitted by default.
    attention = sum("attention" in t for t in types)
    mamba = sum("mamba" in t for t in types)
    conv = sum("conv" in t for t in types)
    dim = cfg.get("head_dim", cfg["hidden_size"] // cfg.get("num_attention_heads", 1))
    kv = HOT_KV_TOKENS * attention * 2 * cfg.get("num_key_value_heads", 0) * dim * 2
    state = 0; convstate = 0
    # Scheduler-facing layer graph with actual tensor shapes and G64 byte budgets,
    # intentionally UNMAPPED to timings while target kernels and state compression
    # have not been validated. Dependencies are strictly sequential between layers.
    graph = []
    for layer_idx, layer_kind in enumerate(types):
        prefix = f"model.layers.{layer_idx}."
        alt_prefix = f"backbone.layers.{layer_idx}."
        projections = [x for x in mats if x["name"].startswith((prefix, alt_prefix))]
        aux = [x for x in extra if x["name"].startswith((prefix, alt_prefix))]
        graph.append({
            "layer": layer_idx, "mixer": layer_kind,
            "sequential_after": layer_idx - 1 if layer_idx else None,
            "projection_ops": [{"name": x["name"], "shape": x["shape"],
                                "packed_g64_bytes_hypothetical": group64_matrix_bytes(x["shape"]),
                                "MACs_per_token": x["parameters"]} for x in projections],
            "other_tensors": [x["name"] for x in aux],
            "unmapped_semantic_ops": (["selective_scan"] if "mamba" in layer_kind else
                                      ["finite_causal_conv"] if "conv" in layer_kind else
                                      ["grouped_query_attention", "softmax", "kv_state"]),
        })
    if len(graph) != counts:
        raise AssertionError("graph count")
    mapped_projection_count = sum(len(g["projection_ops"]) for g in graph)
    if mapped_projection_count != len(mats):
        raise ValueError("checkpoint projection matrices not assigned to layers")
    if kind == "granitemoehybrid":
        state = mamba * cfg["mamba_n_heads"] * cfg["mamba_d_head"] * cfg["mamba_d_state"] * 2
        conv_width = next(x["shape"][0] for x in tensors if x["name"].endswith("mamba.conv1d.weight"))
        convstate = mamba * conv_width * (cfg["mamba_d_conv"] - 1) * 2
    elif kind == "lfm2":
        convstate = conv * cfg["conv_dim"] * cfg["conv_L_cache"] * 2
    elif kind == "mamba":
        state = mamba * cfg["d_inner"] * cfg["state_size"] * 2
        convstate = mamba * cfg["d_inner"] * (cfg["conv_kernel"] - 1) * 2
    return {
        "schema": "tensor64-published-checkpoint-header-roofline-v1",
        "kind": "CHECKPOINT_GEOMETRY_AND_ANALYTIC_PI_ONLY_NOT_FULL_SIM",
        "model": source["repo"], "revision": source["revision"], "source": source["source"],
        "checkpoint_file_bytes": header["checkpoint_bytes"],
        "checkpoint_header_sha256": header["header_sha256"],
        "checkpoint_parameters": header["parameter_count"],
        "tensor_count": header["tensor_count"],
        "architecture": {
            "family": kind, "layers": counts, "layer_sequence": types,
            "layer_counts": dict(tally), "vocab": cfg["vocab_size"],
            "hidden": cfg["hidden_size"], "tied_head": tied,
            "number_of_experts": cfg.get("num_local_experts", 0),
        },
        "group64_unconverted_hypothesis": {
            "projection_tensors": len(mats), "projection_matrix_bytes_per_token": mat_bytes,
            "head_matrix_bytes_per_token": head_bytes,
            "total_dense_matrix_bytes_per_token": pi_bytes,
            "PI_only_floor_seconds": round(pi_bytes / PI_BPS, 4),
            "PI_rate_physical_decimal_bytes_per_second": PI_BPS,
            "matrix_input_not_multiple64": malformed_g64,
            "assumption": "all dense 2D tensor matrices streamed once per token; tied head streamed once; other tensors assumed resident",
            "nonprojected_BF16_or_F32_bytes": sum(x["parameters"] * (4 if x["dtype"] == "F32" else 2) for x in extra),
            "quantization_status": "hypothetical_no_numeric_equivalence_or_kernel",
        },
        "resident_state_memory": {
            "assumed_hot_kv_tokens": HOT_KV_TOKENS,
            "BF16_KV_bytes": kv,
            "BF16_Mamba_state_bytes": state,
            "BF16_convolution_history_bytes": convstate,
            "BF16_total_before_scratch_bytes": kv + state + convstate,
            "BF16_state_alone_exceeds_8MiB": (kv + state + convstate) > 8 * (1 << 20),
            "state_compression_numeric_equivalence": "UNTESTED",
        },
        "operator_mapping": {
            "per_layer_unmapped_graph": graph,
            "linear": [x["name"] for x in mats],
            "head": head["name"],
            "conv_weights": [x["name"] for x in extra if ".conv." in x["name"] or ".conv1d." in x["name"]],
            "missing_calibration": [
                "model-specific compressed linear kernel", "Mamba state update",
                "Liquid finite convolution kernel", "GQA + softmax",
                "CPU activation/norm", "overlap/dispatch", "memory highwater",
            ],
        },
        "full_model_timing_prediction": None,
        "physical_model_decode_measurement": None,
        "valid_for_general_simulator_accuracy_claims": False,
    }


def main() -> None:
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--refresh", action="store_true", help="retrieve headers via exact range requests")
    a.add_argument("--out", type=Path, default=DEST)
    opts = a.parse_args()
    opts.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for key, name in MODELS.items():
        source = json.loads((SOURCE / name).read_text())
        cache = opts.out / f"{key}.safetensors-header.json"
        if opts.refresh:
            hdr = acquire_header(source)
            cache.write_text(json.dumps(hdr, sort_keys=True, indent=2) + "\n")
        else:
            hdr = json.loads(cache.read_text())
        if hdr["revision"] != source["revision"] or hdr["parameter_count"] != source["parameters_from_checkpoint_safetensors"]:
            raise ValueError("header and source revision drift: " + key)
        row = plan(source, hdr)
        (opts.out / f"{key}.workload.json").write_text(json.dumps(row, sort_keys=True, indent=2) + "\n")
        rows.append(row)
    lines = [
        "# Actual pinned IBM, LiquidAI and Mamba checkpoint structure",
        "",
        "Based on exact safetensors binary headers (not synthetic weights), pinned public model configs and the cartridge bus rate in codesign/pwd0.json.",
        "INT4 g64 packing here is HYPOTHETICAL. Reported transfer times are PI-only floors, NOT a full-model latency simulator or tokens/s.",
        "This header extractor does not download weights. Original IBM/Liquid checkpoint files were separately verified and saved in the private asset workspace.",
        "No numerical-equivalence or physical N64 decode is asserted.",
        "",
        "| Model | Layer types | Actual tensors | INT4 matrix stream/token | PI floor | BF16 state incl. 256 hot KV |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for p in rows:
        layers = ", ".join(f"{k}={v}" for k,v in p["architecture"]["layer_counts"].items())
        q = p["group64_unconverted_hypothesis"]; st = p["resident_state_memory"]
        lines.append(f"| {p['model']} | {layers} | {p['tensor_count']} | "
                     f"{q['total_dense_matrix_bytes_per_token']/(1<<20):.2f} MiB | "
                     f"{q['PI_only_floor_seconds']:.2f} s | "
                     f"{st['BF16_total_before_scratch_bytes']/(1<<20):.2f} MiB |")
    lines += [
        "", "Important: IBM Granite 4.0-H-350M has 0 MoE experts despite GraniteMoeHybrid class name.",
        "Its Mamba2 recurrent BF16 state alone exceeds N64 RDRAM; compression/tiling must be explicitly numerically verified.",
        "LFM2.5 has short convolution plus GQA; pure Mamba 130M is an additional all-state-space control.",
        "Head weights are transferred once/token; plain tensor weight bytes do NOT capture quantization quality, CPU/RSP overhead,",
        "Mamba state updates, DSP kernels, parallel transfers, buffering, or actual N64 total latency.",
    ]
    (opts.out / "HEADER_ROOFLINES.md").write_text("\n".join(lines) + "\n")
    for p in rows:
        print(p["model"], p["architecture"]["layer_counts"],
              "PI-floor-seconds", p["group64_unconverted_hypothesis"]["PI_only_floor_seconds"],
              "BF16-state-bytes", p["resident_state_memory"]["BF16_total_before_scratch_bytes"])


if __name__ == "__main__":
    main()
