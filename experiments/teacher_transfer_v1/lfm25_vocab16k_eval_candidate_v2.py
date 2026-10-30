#!/usr/bin/env python3
"""Paired Stage A score for a v2 16K healing candidate; selection role only."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

try:
    from . import lfm25_base_vocab16k_heal_v1 as heal
    from . import lfm25_vocab16k_eval_pair_v1 as evaluator
    from . import lfm25_vocab16k_heal_train_v1 as v1
    from . import lfm25_vocab16k_heal_train_v2 as v2
except ImportError:  # direct script invocation on WRX
    import lfm25_base_vocab16k_heal_v1 as heal
    import lfm25_vocab16k_eval_pair_v1 as evaluator
    import lfm25_vocab16k_heal_train_v1 as v1
    import lfm25_vocab16k_heal_train_v2 as v2


LABEL = "UNCLEAN"
SCHEMA = "tensor64-lfm25-vocab16k-stagea-paired-score-v2"


def score_candidate(args: argparse.Namespace) -> dict[str, Any]:
    gate = heal.verify_cuda_gate(args.admitted_receipt, args.admitted_receipt_sha256, "cuda:0")
    if (args.panel_manifest.is_symlink() or not args.panel_manifest.is_file() or
            evaluator.sha256_file(args.panel_manifest) != args.panel_manifest_sha256):
        raise ValueError("selection panel manifest SHA-256 mismatch")
    panel, docs = evaluator.load_panel(args.panel_root, args.panel_manifest,
                                       args.panel_manifest_sha256)
    initial = v1.validate_initial_checkpoint(args.model_dir)
    if initial["manifest_sha256"] != v1.TRANSPLANT_MANIFEST_SHA256:
        raise ValueError("step-zero model is not the pinned 8B LFM transplant")
    if args.candidate_manifest.is_symlink() or not args.candidate_manifest.is_file():
        raise ValueError("v2 healing manifest must be a regular file")
    candidate_sha = evaluator.sha256_file(args.candidate_manifest)
    candidate = json.loads(args.candidate_manifest.read_text(encoding="utf-8"))
    expected = {
        "schema": v2.SCHEMA, "label": LABEL,
        "candidate_version": "v2-eos-overlap-trust-region-20261030",
        "base_transplant_manifest_sha256": initial["manifest_sha256"],
        "target_tokenizer_sha256": v2.TOKENIZER_SHA256,
        "train_manifest_sha256": v2.TRAIN_MANIFEST_SHA256,
        "train_role": "train", "training_steps": 100,
        "sequence_length": 64, "learning_rate": 1e-5,
        "per_row_relative_l2_trust_cap": 0.01,
    }
    for key, value in expected.items():
        if candidate.get(key) != value:
            raise ValueError(f"candidate manifest has unexpected {key}")
    if candidate.get("lockbox_access") != "none; lockbox paths and receipt were not opened":
        raise ValueError("candidate manifest does not attest lockbox exclusion")
    if (args.overlay.is_symlink() or not args.overlay.is_file() or
            evaluator.sha256_file(args.overlay) != candidate.get("overlay_file_sha256")):
        raise ValueError("v2 overlay is not the hash-pinned candidate artifact")
    if args.tokenizer_json.is_symlink() or not args.tokenizer_json.is_file() or v1.sha256_file(args.tokenizer_json) != v2.TOKENIZER_SHA256:
        raise ValueError("target tokenizer differs from the selected 16K tokenizer")

    gate = heal.verify_cuda_gate(args.admitted_receipt, args.admitted_receipt_sha256, "cuda:0")
    import torch
    from safetensors.torch import load_file
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM

    if torch.cuda.device_count() != 1:
        raise ValueError("scoring launch must expose exactly one admitted physical GPU")
    tokenizer = Tokenizer.from_file(str(args.tokenizer_json))
    if tokenizer.get_vocab_size(with_added_tokens=True) != 16_384:
        raise ValueError("runtime tokenizer does not have exactly 16,384 effective IDs")
    config = json.loads((args.model_dir / "config.json").read_text(encoding="utf-8"))
    if (config.get("bos_token_id"), config.get("eos_token_id"), config.get("pad_token_id")) != (16_373, 16_378, 1):
        raise ValueError("resized model special-token IDs differ from the pinned mapping")
    gate = heal.verify_cuda_gate(args.admitted_receipt, args.admitted_receipt_sha256, "cuda:0")
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        str(args.model_dir), local_files_only=True, torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True, device_map="cuda:0")
    if model.__class__.__name__ != "Lfm2MoeForCausalLM":
        raise ValueError(f"unexpected loaded architecture class {model.__class__.__name__}")
    overlay_tensors = load_file(str(args.overlay), device="cpu")
    if set(overlay_tensors) != {"tied_vocab_embedding.weight"}:
        raise ValueError("v2 overlay has unexpected tensor keys")
    gate = heal.verify_cuda_gate(args.admitted_receipt, args.admitted_receipt_sha256, "cuda:0")
    score = evaluator.score_model_pair(model, tokenizer, docs,
                                       overlay_tensors["tied_vocab_embedding.weight"],
                                       args.window_bytes, args.batch_size)
    torch.cuda.synchronize()
    score.update({
        "schema": SCHEMA, "label": LABEL, "evidence": "HOST / UNCLEAN",
        "evaluation_role": panel["data_role"],
        "selection_panel_manifest_sha256": args.panel_manifest_sha256,
        "selection_receipt_sha256": panel["selection_receipt_sha256"],
        "train_receipt_sha256": panel["train_receipt_sha256"],
        "train_manifest_sha256": panel["train_manifest_sha256"],
        "train_selection_split_check": panel["split_check"],
        "base_transplant_manifest_sha256": initial["manifest_sha256"],
        "healing_manifest_sha256": candidate_sha,
        "overlay_sha256": candidate["overlay_file_sha256"],
        "target_tokenizer_sha256": v2.TOKENIZER_SHA256,
        "model_revision": heal.SOURCE_REVISION,
        "candidate_version": candidate["candidate_version"],
        "candidate_training_steps": candidate["training_steps"],
        "candidate_learning_rate": candidate["learning_rate"],
        "candidate_sequence_length": candidate["sequence_length"],
        "candidate_per_row_relative_l2_cap": candidate["per_row_relative_l2_trust_cap"],
        "bos_token_id": int(model.config.bos_token_id),
        "eos_token_id": int(model.config.eos_token_id),
        "pad_token_id": int(model.config.pad_token_id),
        "window_utf8_bytes": args.window_bytes, "batch_size": args.batch_size,
        "dtype": "bfloat16", "elapsed_seconds": time.perf_counter() - started,
        "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        "admitted_launch": gate, "residuals": heal.RESIDUALS,
        "lockbox_access": "none; scorer accepts only the selection role and never opens lockbox receipt or paths",
    })
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError("score output is create-only")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(score, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
                           encoding="utf-8")
    return score


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--overlay", type=Path, required=True)
    parser.add_argument("--candidate-manifest", type=Path, required=True)
    parser.add_argument("--tokenizer-json", type=Path, required=True)
    parser.add_argument("--panel-root", type=Path, required=True)
    parser.add_argument("--panel-manifest", type=Path, required=True)
    parser.add_argument("--panel-manifest-sha256", required=True)
    parser.add_argument("--window-bytes", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--admitted-receipt", type=Path, required=True)
    parser.add_argument("--admitted-receipt-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.window_bytes < 1 or args.batch_size < 1:
            raise ValueError("window size and batch size must be positive")
        score = score_candidate(args)
        print(json.dumps(score, ensure_ascii=False, sort_keys=True))
        return 0
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
