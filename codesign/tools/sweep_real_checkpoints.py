#!/usr/bin/env python3
"""Checkpoint-pinned N64 streaming roofline screen, NOT a full-decoder prediction.

Inputs are real published checkpoint config.json and safetensors parameter-count metadata,
pinned to immutable Hugging Face commit SHAs. This deliberately does not claim the new
Tensor64 e2e stage model transfers to other architecture families or quantizations.

Examples:
  python3 codesign/tools/sweep_real_checkpoints.py
  python3 codesign/tools/sweep_real_checkpoints.py --offline
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "codesign" / "candidates" / "real-checkpoints-v1"
PINS = ROOT / "docs" / "research" / "model_configs" / "manifest.json"
ADDITIONAL = [
    "tiiuae/Falcon-H1-Tiny-90M-Instruct",
    "HuggingFaceTB/SmolLM2-135M-Instruct",
    "state-spaces/mamba-130m-hf",
    "EleutherAI/pythia-70m",
    "EleutherAI/pythia-160m",
]
PI_MBPS = {"physical_PWD5": 14.763, "physical_older": 11.980}  # decimal MB/s
G64_BYTES_PER_64_WEIGHTS = {"int4_affine_codes_scale_bias": 36, "int2_affine_codes_scale_bias": 20}
FALCON_PACK = ROOT / "data" / "falcon-h1-tiny-90m-g64.t64f"
SMOL_WEIGHTS = ROOT / "eval_outputs" / "open_checkpoints" / "smollm2-135m-instruct-12fd25f77366fa6b3b4b768ec3050bf629380bac" / "model.safetensors"


def load_url(url: str) -> dict:
    request = urllib.request.Request(url, headers={"User-Agent": "Tensor64-checkpoint-study/0.1"})
    with urllib.request.urlopen(request, timeout=15) as r:
        return json.load(r)


def source_snapshot(repo: str, existing: dict | None, offline: bool, source_dir: Path) -> dict:
    safe = repo.replace("/", "--")
    target = source_dir / (safe + ".json")
    if target.exists():
        return json.loads(target.read_text())
    if existing and existing.get("revision") and existing.get("safetensors"):
        meta = existing
    elif not offline:
        meta = load_url("https://huggingface.co/api/models/" + repo)
    else:
        raise FileNotFoundError("missing pinned metadata for " + repo)
    revision = meta.get("revision") or meta.get("sha")
    st = meta.get("safetensors") or {}
    total = st.get("total")
    if not revision or not isinstance(total, int) or total <= 0:
        raise ValueError("checkpoint lacks immutable commit and verified parameter count: " + repo)
    config = None
    config_error = None
    cached = ROOT / "docs" / "research" / "model_configs" / str(meta.get("config_file") or "")
    if existing and existing.get("config_file") and cached.is_file():
        config = json.loads(cached.read_text())
    elif not offline:
        try:
            config = load_url(f"https://huggingface.co/{repo}/resolve/{revision}/config.json")
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
            config_error = str(e)
    snap = {
        "repo": repo, "revision": revision, "parameters_from_checkpoint_safetensors": total,
        "dtype_parameter_breakdown": st.get("parameters"), "license": meta.get("license"),
        "config": config, "config_error": config_error,
        "source": f"https://huggingface.co/{repo}/tree/{revision}",
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(snap, indent=2, sort_keys=True) + "\n")
    return snap


def evaluate(s: dict) -> dict:
    c = s.get("config") or {}
    p = s["parameters_from_checkpoint_safetensors"]
    family = c.get("model_type") or "restricted_config"
    n = c.get("num_hidden_layers", c.get("n_layer"))
    layers = c.get("layer_types") or []
    moe = bool(c.get("num_local_experts", 0)) or "MobileMoE" in s["repo"] or (
        "moe" in str(family).lower() and c.get("num_local_experts") is None
    )
    tied = c.get("tie_word_embeddings", c.get("tie_embedding"))
    d = c.get("hidden_size", c.get("d_model"))
    vocab = c.get("vocab_size")
    # When embeddings are untied, the input table only needs a one-row lookup;
    # its per-token PI read is not proportional to its full parameter count.
    unused_embed = (d * vocab - d) if (tied is False and isinstance(d, int) and isinstance(vocab, int)) else 0
    dense_active = p - unused_embed
    if moe or not c:
        dense_active = None  # No defensible active/total split for sparse or inaccessible configs.
    result = {
        "model_id": s["repo"], "revision": s["revision"], "source": s["source"],
        "family": family, "layer_count": n, "layer_types": layers,
        "parameters": p, "hidden_size": d, "vocabulary_size": vocab,
        "tie_word_embeddings": tied, "moe": moe,
        "params_excluding_input_only_embedding": dense_active,
        "checkpoint_config_sha256": hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest() if c else None,
        "model_config_available": bool(c),
        "status": "unresolved_sparse_experts" if moe else ("pinned_metadata_only_no_per_token_prediction" if not c else "checkpoint_config_screened"),
        "readout": {},
    }
    for fmt, bytes_per_64 in G64_BYTES_PER_64_WEIGHTS.items():
        # Hypothetical post-conversion INT4/INT2; source checkpoint remains real, but
        # conversion, numerical fidelity and implementation are NOT verified.
        all_bytes = math.ceil(p / 64) * bytes_per_64
        active_bytes = math.ceil(dense_active / 64) * bytes_per_64 if dense_active is not None else None
        result["readout"][fmt] = {
            "packed_total_bytes_est": all_bytes,
            "fits_flat_64MiB_by_weights_alone": all_bytes <= (64 << 20),
            "fits_extended_512MiB_by_weights_alone": all_bytes <= (512 << 20),
            "streamed_bytes_if_all_used_est": active_bytes,
            "PI_only_seconds_if_all_used": {
                rate: round(active_bytes / (mbps * 1e6), 3) for rate, mbps in PI_MBPS.items()
            } if active_bytes is not None else None,
            "PI_only_seconds_best_case_4MiB_pinned_weights": {
                rate: round(max(0, active_bytes - (4 << 20)) / (mbps * 1e6), 3)
                for rate, mbps in PI_MBPS.items()
            } if active_bytes is not None else None,
        }
    return result


def make_report(rows: list[dict]) -> str:
    lines = [
        "# Published checkpoint simulation: initial transfer rooflines (2026-10-15)",
        "",
        "All parameter counts originate in the published checkpoint's Hugging Face safetensors metadata, with commit SHA and config snapshot pinned.",
        "Model checkpoint parameters are real; G64 packed sizes are **hypothetical quantizations** of those checkpoints, NOT validated INT4/INT2 conversions.",
        "No weights are downloaded or trained by this script. Local Falcon pack and SmolLM2 safetensors exist separately.",
        "Times below are **PI-transfer-only conditional lower bounds** for loading all per-token weights using a single streaming pass.",
        "They are NOT full-token latency, not scheduler output and not proof of numerical viability. CPU, RSP, KV, Mamba, conv, gating, head,",
        "prefill, unmeasured dispatch, DMA access behavior, cartridge bank switching and real weight quantization can all raise latency.",
        "Source checkpoint architecture may allow different residency/weight reuse. Restricted config or MoE must not get a false point estimate.",
        "",
        "| Published checkpoint | Params | Type | INT4 G64 pack MiB* | Flat 64 MiB? | Full-stream PI floor at 14.763 MB/s | Status |",
        "|---|---:|---|---:|:---:|---:|---|",
    ]
    for r in sorted(rows, key=lambda r: r["parameters"]):
        q = r["readout"]["int4_affine_codes_scale_bias"]
        sec = q["PI_only_seconds_if_all_used"]
        lines.append(
            f"| [{r['model_id']}]({r['source']}) | {r['parameters']/1e6:.1f}M | "
            f"{r['family']} | {q['packed_total_bytes_est']/(1<<20):.1f} | "
            f"{'yes' if q['fits_flat_64MiB_by_weights_alone'] else 'no'} | "
            f"{sec['physical_PWD5']:.2f} s" if sec else
            f"| [{r['model_id']}]({r['source']}) | {r['parameters']/1e6:.1f}M | "
            f"{r['family']} | {q['packed_total_bytes_est']/(1<<20):.1f} | "
            f"{'yes' if q['fits_flat_64MiB_by_weights_alone'] else 'no'} | n/a | {r['status']} |"
        )
        if sec:
            lines[-1] += f" | {r['status']} |"
    lines += [
        "",
        "*INT4 affine G64 assumes 32 code bytes plus 2 BF16 scale and 2 BF16 bias bytes per 64 weights. Conversion and padded shapes can increase bytes.",
        "The 4MiB-residency optimistic counterfactual and INT2 scenarios are retained in results.json; neither is presented as tested.",
        "",
        "## Actual Falcon reference, separate from model-agnostic estimates",
        "",
        "Historical Falcon-H1 90M packed file from this repository is 52,104,960 bytes (if present).",
        "The October 3 Ares K=21 scenario logged 47,999,008 issued bytes/token at step 10; this is a guest-model observation",
        "and is not an independent physical N64 throughput measurement.",
        "If an identical 47,999,008 bytes were transferred by the physical SC64 at 14.763 decimal MB/s,",
        f"the PI-only floor would be {47_999_008/(14.763e6):.2f} s, or {47_999_008/(11.98e6):.2f} s at the older rate.",
        "No independent full-Falcon physical decode time or validated whole-model prediction is asserted.",
        "",
        "## What remains to turn these into real decoder simulations",
        "",
        "1. Map pinned safetensors tensor names, shapes, tied-head and active-vs-inactive tensors to Tensor64 operations; verify the exact packed weight bytes.",
        "2. Lower to existing model_candidate manifest / Timeloop / Chakra representation, tracking unsupported ops and missing kernels explicitly.",
        "3. Measure the real Falcon H1 Mamba, attention, epilogue and streaming schedule on hardware, then freeze a timing prediction for a second published checkpoint.",
        "4. Compare physical-vs-predicted stage latency; do not transfer the +2.9% synthetic-decoder result to published models.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--offline", action="store_true", help="use existing source snapshots; no HF requests")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args()
    manifest = json.loads(PINS.read_text())
    existing = {x["model_id"]: x for x in manifest["models"]}
    all_ids = sorted(set(existing) | set(ADDITIONAL))
    rows = []
    for model in all_ids:
        try:
            snap = source_snapshot(model, existing.get(model), args.offline, args.out / "source_snapshots")
            rows.append(evaluate(snap))
        except Exception as e:
            rows.append({"model_id": model, "error": str(e)})
    scored = [r for r in rows if "readout" in r]
    data = {
        "schema": "tensor64-real-checkpoint-transfer-screen-v1",
        "method": "pinned real safetensors metadata -> hypothetical group64 packed bytes -> physically measured PI-transfer-only bound",
        "physical_pi_decimal_MB_s": PI_MBPS,
        "is_full_model_simulation": False,
        "is_physical_falcon_validation": False,
        "existing_local_packed_falcon_bytes": FALCON_PACK.stat().st_size if FALCON_PACK.is_file() else None,
        "existing_local_real_smollm2_safetensors_bytes": SMOL_WEIGHTS.stat().st_size if SMOL_WEIGHTS.is_file() else None,
        "falcon_ares_k21_step10_issued_bytes": 47_999_008,
        "candidates": rows,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    (args.out / "REPORT.md").write_text(make_report(scored))
    print(f"{len(scored)} checkpoint-sourced candidates; {len(rows)-len(scored)} unresolved")
    print("Wrote", args.out / "REPORT.md")
    for r in sorted(scored, key=lambda r: r["parameters"]):
        q = r["readout"]["int4_affine_codes_scale_bias"]
        sec = q["PI_only_seconds_if_all_used"]
        print(f"{r['model_id']:<43} {r['parameters']/1e6:>6.1f}M   {sec['physical_PWD5'] if sec else 'n/a':>6} s PI-only (int4 scenario)")


if __name__ == "__main__":
    main()
