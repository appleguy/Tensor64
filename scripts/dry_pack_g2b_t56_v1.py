#!/usr/bin/env python3
"""T-56 CPU-only diagnostic: exact checkpoint, failed pack stages, byte bounds.

This does not implement a missing target ABI or produce a deployment certificate.
Run with the existing Tensor64 CPU PyTorch environment. All binary output stays
under the caller's private --out directory; source inputs are copied and hashed.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.t64_quality.t64cs_hybrid import T64CSConfig, T64CSHybrid
from scripts import export_cdb3_x5v6_v1 as exporter
from scripts import emit_deployment_layout_v1 as layout
from benchmarks.n64 import generate_tokenizer_asset as tokenizer_asset


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def tiled(rows, cols):
    assert rows % 8 == 0 and cols % 64 == 0, (rows, cols)
    return rows * cols // 2 + rows * cols // 512 * 2


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--reuse-checkpoint", type=Path,
                    help="reuse a recorded checkpoint without repeating initialization")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    arch = ROOT / "experiments/teacher_transfer_v1/lightning16k_moe_engram_rank128_arch_draft_v1.json"
    cfg_dict = json.loads(arch.read_text())
    cfg = T64CSConfig(**cfg_dict)
    sources = [arch, Path(__file__), ROOT / "scripts/export_cdb3_x5v6_v1.py",
               ROOT / "scripts/emit_deployment_layout_v1.py",
               ROOT / "experiments/t64_quality/t64cs_hybrid.py",
               ROOT / "experiments/t64_quality/engram_v2.py",
               ROOT / "benchmarks/n64/generate_tokenizer_asset.py",
               ROOT / "tools/t64calc/main.go", ROOT / "tools/t64calc/layout.go", a.tokenizer]
    source_hashes = {str(p): digest(p) for p in sources}
    (a.out / "arch.json").write_bytes(arch.read_bytes())
    (a.out / "tokenizer.json").write_bytes(a.tokenizer.read_bytes())
    torch.set_num_threads(4)
    if a.reuse_checkpoint:
        saved = torch.load(a.reuse_checkpoint, map_location="cpu", weights_only=True)
        assert saved["config"] == cfg_dict and saved["seed"] == 1996 and saved["qat_scale"] == "q15"
        assert saved["tokenizer_sha256"] == source_hashes[str(a.tokenizer)]
        with torch.device("meta"):
            model = T64CSHybrid(cfg)
        model.load_state_dict(saved["model"], assign=True)
    else:
        torch.manual_seed(1996)
        model = T64CSHybrid(cfg).cpu()
    model.qat_scale = "q15"
    model.engram.qat_scale = "q15"
    state = model.state_dict()
    checkpoint = a.reuse_checkpoint or a.out / "random_seed1996_q15.pt"
    if not a.reuse_checkpoint:
        torch.save({"model": state, "config": cfg_dict, "seed": 1996,
                    "qat_scale": "q15", "status": "UNCLEAN / RANDOM_INIT / NO_TRAINING",
                    "tokenizer_sha256": source_hashes[str(a.tokenizer)]}, checkpoint)
    stages = [{"stage": "checkpoint", "status": "PASS", "bytes": checkpoint.stat().st_size,
               "sha256": digest(checkpoint), "path": str(checkpoint), "reused": bool(a.reuse_checkpoint),
               "parameters": sum(p.numel() for p in model.parameters()),
               "state_tensor_bytes": sum(t.numel() * t.element_size() for t in state.values())}]

    def run_stage(name, argv, expected):
        result = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, check=False)
        (a.out / (name + ".stdout.txt")).write_text(result.stdout)
        (a.out / (name + ".stderr.txt")).write_text(result.stderr)
        stages.append({"stage": name, "status": "PASS" if result.returncode == 0 else "BLOCKED",
                       "exit_code": result.returncode, "argv": argv,
                       "expected_output_exists": expected.exists(),
                       "output_sha256": digest(expected) if expected.is_file() else None,
                       "stdout_sha256": digest(a.out / (name + ".stdout.txt")),
                       "stderr_sha256": digest(a.out / (name + ".stderr.txt"))})

    run_stage("export", [sys.executable, "scripts/export_cdb3_x5v6_v1.py", "--checkpoint", str(checkpoint),
                          "--config", str(a.out / "arch.json"), "--out", str(a.out / "export")],
              a.out / "export/manifest.json")
    run_stage("tokenizer_asset", [sys.executable, "benchmarks/n64/generate_tokenizer_asset.py",
                                   str(a.out / "tokenizer.json"), str(a.out / "tokenizer.asset")],
              a.out / "tokenizer.asset")
    # The ByteLevel packer is size-parametric internally. Its stock CLI fixes
    # 8192; exercise the existing implementation with the explicit 16K constant
    # in this process only. No N64 reader or runtime integration is implied.
    tokenizer_asset.VOCAB_SIZE = cfg.vocab_size
    tok_asset = a.out / "tokenizer_16k_diagnostic.asset"
    tok_asset.write_bytes(tokenizer_asset.build_asset(a.out / "tokenizer.json"))
    header = tokenizer_asset.HEADER.unpack_from(tok_asset.read_bytes())
    assert header[2] == 16384 and header[3] == 6 * 16384
    assert len(tok_asset.read_bytes()) == tokenizer_asset.HEADER.size + header[3] + header[4]
    stages.append(dict(stage="tokenizer_16k_diagnostic", status="HOST_ONLY",
                       bytes=tok_asset.stat().st_size, sha256=digest(tok_asset),
                       index_bytes=header[3], raw_pool_bytes=header[4],
                       caveat="existing packer with VOCAB_SIZE=16384; stock CLI and N64 reader not extended"))
    # Report all independent config mismatches, not only the first CLI error.
    mismatches = []
    probe = cfg_dict.copy()
    while True:
        try:
            exporter.validate_config(T64CSConfig(**probe))
            break
        except ValueError as error:
            msg = str(error)
            mismatches.append(msg)
            if not msg.startswith("unsupported CDB3 config "):
                break
            key = msg.split()[3].split("=")[0]
            # Only diagnose the three documented constraints. Never export the
            # substituted config or call it the requested architecture.
            if key not in {"vocab_size", "kv_share_loops", "head_rank"}:
                break
            probe[key] = {"vocab_size": 8192, "kv_share_loops": False, "head_rank": None}[key]

    tensor_rows = []
    for name, p in model.named_parameters():
        if name.startswith("engram.tables."):
            size = math.ceil(p.shape[0] / 15) * 512
            kind, component = "INT4+FP16 row scale; 15 rows/sector", "engram_sd"
        elif p.ndim == 3 and ".experts." in name:
            size = tiled(p.shape[0] * p.shape[2], p.shape[1])
            kind, component = "INT4+Q15 8x64", "experts"
        elif name in ("head_a", "head_b"):
            size = tiled(p.shape[1], p.shape[0])
            kind, component = "INT4+Q15 8x64; missing target ABI", "head"
        elif p.ndim == 2 and "routers." not in name and "step_embed" not in name:
            size = tiled(*p.shape)
            kind = "INT4+Q15 8x64"
            component = "embedding" if name == "embedding.weight" else (
                "engram_projections" if name.startswith("engram.") else "core")
        else:
            size = p.numel() * 4
            kind, component = "BE FP32", "auxiliary"
        tensor_rows.append(dict(name=name, shape=list(p.shape), params=p.numel(), bytes=size,
                                encoding=kind, component=component))
    totals = {}
    for row in tensor_rows:
        totals[row["component"]] = totals.get(row["component"], 0) + row["bytes"]
    write(a.out / "tensor_payload_bounds.json", tensor_rows)
    # Existing B07 placeholder schedule, with exact source-shaped KV geometry.
    # Preserve its conservative, unmeasured reservations and add explicit outputs.
    config = layout.example_config()
    config["model"] = dict(cfg_dict, model_id="g2b_t56_declared_only")
    config["deployment"]["context_length"] = 256
    for region in config["deployment"]["regions"]:
        if region["id"] == "resident_weights":
            region["size_bytes"] = totals["auxiliary"] + totals["engram_projections"] + cfg.max_seq_len * 32 * 4 * 2
            region["basis"] = "Conditional resident FP32 auxiliary + packed Engram projections + FP32 RoPE; ABI absent"
        elif region["id"] == "expert_bank":
            region["size_bytes"] = 2 * totals["experts"] // (cfg.n_groups * cfg.n_physical_layers * cfg.num_experts)
            region["buffer_count"] = 2
            region["basis"] = "Conditional two complete top-1 expert slabs; schedule unimplemented"
        elif region["id"] == "core_stream":
            region["size_bytes"] = 3 * totals["core"] // (cfg.n_groups * cfg.n_physical_layers)
            region["buffer_count"] = 3
            region["basis"] = "Conditional two loop-reused layers plus one prefetched layer; schedule unimplemented"
    for name, size in [("logits_f32", 4 * cfg.vocab_size), ("q6_i32", 4 * cfg.vocab_size),
                       ("rsp_raw_i32", max(65536, 4 * cfg.vocab_size)), ("rsp_guards", 128),
                       ("factor_intermediates", 8 * cfg.head_rank)]:
        config["deployment"]["regions"].append(dict(id=name, size_bytes=size, buffer_count=1,
                                                       basis="study-v2 output accounting; target runtime absent"))
    # Engram has SD backing in the current footprint contract. B07 has no SD
    # address space. Omitting it here is explicit, never a whole-image claim.
    config["deployment"]["assets"] = [
        dict(id=name, size_bytes=size, destination_region=dest) for name, size, dest in [
            ("embedding", totals["embedding"], "pi_input"), ("head", totals["head"], "head_stream"),
            ("core", totals["core"], "core_stream"), ("experts", totals["experts"], "expert_bank"),
            ("auxiliary", totals["auxiliary"] + totals["engram_projections"], "pi_input"),
            ("derived_rope", cfg.max_seq_len * 32 * 4 * 2, "pi_input"),
            ("tokenizer_json_proxy", a.tokenizer.stat().st_size, "pi_input")]]
    write(a.out / "layout_source_payload_config.json", config)
    run_stage("layout_source_payload", [sys.executable, "scripts/emit_deployment_layout_v1.py", "--config",
               str(a.out / "layout_source_payload_config.json"), "--context", "256", "--output",
               str(a.out / "layout_source_payload.json")], a.out / "layout_source_payload.json")
    config["deployment"]["assets"][-1].update(id="tokenizer_16k_diagnostic", size_bytes=tok_asset.stat().st_size)
    write(a.out / "layout_compact_payload_config.json", config)
    run_stage("layout_compact_payload", [sys.executable, "scripts/emit_deployment_layout_v1.py", "--config",
               str(a.out / "layout_compact_payload_config.json"), "--context", "256", "--output",
               str(a.out / "layout_compact_payload.json")], a.out / "layout_compact_payload.json")
    # Separate diagnostic with tiny ROM proxies so B07/t64calc can expose the
    # declared RDRAM map even when actual cart payload exceeds its envelope.
    for asset in config["deployment"]["assets"]:
        asset["size_bytes"] = 64
    write(a.out / "layout_ram_only_config.json", config)
    run_stage("layout_ram_only", [sys.executable, "scripts/emit_deployment_layout_v1.py", "--config",
               str(a.out / "layout_ram_only_config.json"), "--context", "256", "--output",
               str(a.out / "layout_ram_only.json")], a.out / "layout_ram_only.json")
    if (a.out / "layout_ram_only.json").exists():
        ram_map = json.loads((a.out / "layout_ram_only.json").read_text())
        write(a.out / "rdram_declared_ledger.json", [dict(name=r["id"], bytes=r["reserved_bytes"],
              **{"class": "ANALYTIC / PLACEHOLDER"}) for r in ram_map["rdram"]["regions"]])
    rows = model.engram.rows
    logical_engram = sum(rows) * 4 * 34
    # Exact known payload only; omits unknown container/runtime/tokenizer ABI.
    cart_payload = sum(size for key, size in totals.items() if key != "engram_sd")
    tokdoc = json.loads(a.tokenizer.read_text())
    receipt = dict(status="G3_BLOCKED / UNCLEAN", context=256, seed=1996, qat_scale="q15",
                   git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
                   torch_version=torch.__version__, source_sha256=source_hashes, stages=stages,
                   exporter_config_mismatches=mismatches, payload_bytes=totals,
                   cart_payload_lower_bound_without_tokenizer_runtime_headers=cart_payload,
                   cart_payload_lower_bound_margin=66977792 - cart_payload,
                   engram_rows_actual_primes=rows, engram_logical_bytes=logical_engram,
                   engram_sector_bytes=totals["engram_sd"],
                   tokenizer=dict(source_json_bytes=a.tokenizer.stat().st_size,
                                  diagnostic_asset_bytes=tok_asset.stat().st_size,
                                  diagnostic_asset_sha256=digest(tok_asset),
                                  decoder=tokdoc.get("decoder"), vocab_size=len(tokdoc["model"]["vocab"])),
                   fallback_8k_payload_saving=tiled(8192, 512) + tiled(8192, 128),
                   rom_build="BLOCKED: no 16K/r128/shared-loop-KV trained graph runtime; no ROM produced",
                   ares="NOT_RUN: no architecture-compatible ROM; synthetic B07 boot would not test G2-B",
                   elapsed_seconds=time.monotonic() - started,
                   unclean_residuals=layout.RESIDUALS,
                   limitations=["Payload arithmetic, not exported bytes; containers and ABI missing",
                                "Engram SD placement is required; B07 cannot represent its SD extent",
                                "B07 RDRAM reservations are placeholders, not linked runtime measurements",
                                "No GPU, training, physical console, or target latency evidence"])
    if source_hashes != {str(p): digest(p) for p in sources}:
        raise RuntimeError("an input changed during this diagnostic; retain outputs but do not use receipt")
    write(a.out / "receipt.json", receipt)
    print(json.dumps({key: receipt[key] for key in ("status", "payload_bytes", "engram_rows_actual_primes",
                     "cart_payload_lower_bound_without_tokenizer_runtime_headers", "elapsed_seconds")}))


if __name__ == "__main__":
    main()
