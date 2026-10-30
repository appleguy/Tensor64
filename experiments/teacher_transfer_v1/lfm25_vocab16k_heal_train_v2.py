#!/usr/bin/env python3
"""Conservative, EOS-supervised LFM2.5-8B 16K tied-table healing candidate.

HOST / UNCLEAN. V2 is a new experiment; it never edits the pinned v1 model or
overlay. It trains only the exact tied 16K input/output table from verified
train-role text and requires a fresh, supervisor-issued WRX launch receipt.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

try:
    from . import lfm25_base_vocab16k_heal_v1 as heal
    from . import lfm25_vocab16k_heal_train_v1 as v1
except ImportError:  # direct script invocation on WRX
    import lfm25_base_vocab16k_heal_v1 as heal
    import lfm25_vocab16k_heal_train_v1 as v1


LABEL = "UNCLEAN"
SCHEMA = "tensor64-lfm25-vocab16k-healing-overlay-v2"
TRAIN_MANIFEST_SHA256 = v1.TRAIN_MANIFEST_SHA256_1M
TOKENIZER_SHA256 = v1.TARGET_TOKENIZER_SHA256
EOS_ID = 16_378
DEFAULT_LR = 1e-5
DEFAULT_ROW_RELATIVE_CAP = 0.01


def build_token_blocks(train_rows: Iterable[dict[str, Any]], tokenizer: Any,
                       sequence_length: int, eos_id: int = EOS_ID
                       ) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Tile document transitions exactly once; append one EOS target per doc.

    Adjacent blocks share their boundary token. This preserves every next-token
    transition without resetting context at each disjoint v1 block boundary.
    EOS has a zero-width source offset and contributes no UTF-8 context bytes.
    """
    if sequence_length < 2:
        raise ValueError("sequence length must be at least 2 for next-token learning")
    if type(eos_id) is not int or not 0 <= eos_id < 16_384:
        raise ValueError("EOS ID must be inside the resized vocabulary")
    stride = sequence_length - 1
    blocks: list[dict[str, Any]] = []
    token_count = target_count = context_bytes = eos_targets = 0
    for row in train_rows:
        text = row["text"]
        encoding = tokenizer.encode(text, add_special_tokens=False)
        ids, offsets = list(encoding.ids), list(encoding.offsets)
        if len(ids) != len(offsets):
            raise ValueError("tokenizer returned different ID and offset counts")
        if any(type(token_id) is not int or not 0 <= token_id < 16_384 for token_id in ids):
            raise ValueError("train text encoded to an ID outside the resized vocabulary")
        if not ids:
            continue
        if ids[-1] != eos_id:
            ids.append(eos_id)
            offsets.append((0, 0))
        byte_offsets = v1._char_to_byte_offsets(text)
        for start in range(0, len(ids) - 1, stride):
            end = min(start + sequence_length, len(ids))
            chunk = ids[start:end]
            if len(chunk) < 2:
                continue
            spans = [(a, b) for a, b in offsets[start:end] if 0 <= a < b <= len(text)]
            if spans:
                start_char = min(a for a, _ in spans)
                end_char = max(b for _, b in spans)
                span_bytes = byte_offsets[end_char] - byte_offsets[start_char]
            else:
                span_bytes = 0
            block_eos_targets = sum(token_id == eos_id for token_id in chunk[1:])
            blocks.append({
                "input_ids": chunk,
                "target_tokens": len(chunk) - 1,
                "source_span_utf8_bytes": span_bytes,
                "eos_target_tokens": block_eos_targets,
            })
            token_count += len(chunk)
            target_count += len(chunk) - 1
            context_bytes += span_bytes
            eos_targets += block_eos_targets
    if not blocks:
        raise ValueError("train manifest produced no next-token blocks")
    stats = {
        "input_tokens_per_epoch": token_count,
        "blocks_per_epoch": len(blocks),
        "target_tokens_per_epoch": target_count,
        "context_span_utf8_bytes_per_epoch": context_bytes,
        "eos_target_tokens_per_epoch": eos_targets,
        "block_stride": stride,
    }
    return blocks, stats


def rowwise_trust_scales(row_delta_norms: Sequence[float],
                         row_reference_norms: Sequence[float],
                         max_relative_change: float) -> list[float]:
    """Pure-Python scales used by the device projection and CPU fixtures."""
    if (not math.isfinite(max_relative_change) or max_relative_change <= 0 or
            len(row_delta_norms) != len(row_reference_norms)):
        raise ValueError("invalid trust-region inputs")
    scales: list[float] = []
    for delta, reference in zip(row_delta_norms, row_reference_norms):
        if not math.isfinite(delta) or not math.isfinite(reference) or delta < 0 or reference < 0:
            raise ValueError("trust-region norms must be finite and nonnegative")
        limit = max(reference, 1e-12) * max_relative_change * 0.9
        scales.append(1.0 if delta <= limit or delta == 0 else limit / delta)
    return scales


def project_row_trust_region(weight: Any, initial: Any,
                             max_relative_change: float) -> dict[str, float]:
    """Project the tied table into a per-row L2 trust region, in-place."""
    import torch
    if tuple(weight.shape) != (16_384, 2048) or tuple(initial.shape) != tuple(weight.shape):
        raise ValueError("trust-region projection requires the pinned 16K x 2048 table")
    with torch.no_grad():
        delta = weight.float() - initial.float()
        reference_norm = initial.float().norm(dim=1).clamp_min(1e-12)
        delta_norm = delta.norm(dim=1)
        limit = reference_norm * max_relative_change * 0.9
        scales = torch.clamp(limit / delta_norm.clamp_min(1e-12), max=1.0)
        capped_fraction = float((scales < 1.0).float().mean().item())
        weight.copy_(initial + delta * scales[:, None])
        relative = (weight.float() - initial.float()).norm(dim=1) / reference_norm
        return {
            "row_projection_fraction": capped_fraction,
            "max_row_relative_l2_change": float(relative.max().item()),
            "p99_row_relative_l2_change": float(torch.quantile(relative, 0.99).item()),
            "median_row_relative_l2_change": float(torch.quantile(relative, 0.50).item()),
        }


def _validate_model_specials(model_dir: Path) -> dict[str, Any]:
    path = model_dir / "config.json"
    if path.is_symlink() or not path.is_file():
        raise ValueError("resized model config must be a regular file")
    config = json.loads(path.read_text(encoding="utf-8"))
    if (config.get("vocab_size"), config.get("tie_word_embeddings"),
            config.get("bos_token_id"), config.get("eos_token_id"),
            config.get("pad_token_id")) != (16_384, True, 16_373, EOS_ID, 1):
        raise ValueError("resized model vocabulary/tied/special-token config differs from the verified package")
    return config


def validate_only(args: argparse.Namespace) -> dict[str, Any]:
    initial = v1.validate_initial_checkpoint(args.model_dir)
    config = _validate_model_specials(args.model_dir)
    data, rows = v1.validate_train_inputs(args.train_manifest, args.train_root,
                                          args.train_manifest_sha256, args.tokenizer_json)
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(args.tokenizer_json))
    if tokenizer.get_vocab_size(with_added_tokens=True) != 16_384:
        raise ValueError("runtime tokenizer does not have exactly 16,384 effective IDs")
    blocks, stats = build_token_blocks(rows, tokenizer, args.sequence_length)
    return {
        "schema": SCHEMA, "label": LABEL,
        "base_transplant_manifest_sha256": initial["manifest_sha256"],
        "train_manifest_sha256": args.train_manifest_sha256,
        "train_receipt_sha256": data["train_receipt_sha256"],
        "train_role": data["data_role"], "train_documents": data["selected_document_count"],
        "train_utf8_bytes": data["selected_unique_utf8_bytes"],
        "target_tokenizer_sha256": TOKENIZER_SHA256,
        "model_eos_token_id": config["eos_token_id"], "token_blocks": len(blocks),
        **stats,
        "lockbox_access": "none; lockbox paths and receipt were not opened",
        "residuals": heal.RESIDUALS,
    }


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    gate = heal.verify_cuda_gate(args.admitted_receipt, args.admitted_receipt_sha256, "cuda:0")
    initial_meta = v1.validate_initial_checkpoint(args.model_dir)
    config = _validate_model_specials(args.model_dir)
    data, rows = v1.validate_train_inputs(args.train_manifest, args.train_root,
                                          args.train_manifest_sha256, args.tokenizer_json)
    if args.max_steps < 100:
        raise ValueError("the corrected pilot must contain at least 100 steps")
    if args.seed < 0 or not 0 < args.row_relative_cap <= 0.05:
        raise ValueError("seed or per-row trust-region cap is invalid")
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError("v2 healing output path is create-only")
    if not args.output.parent.is_dir() or args.output.parent.is_symlink():
        raise ValueError("healing output parent must exist and may not be a symlink")

    # Stage data/tokenization on CPU, then recheck receipt and lease just before
    # CUDA model load. Raw captures are rejected by verify_cuda_gate.
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(args.tokenizer_json))
    if tokenizer.get_vocab_size(with_added_tokens=True) != 16_384:
        raise ValueError("runtime tokenizer does not have exactly 16,384 effective IDs")
    blocks, block_stats = build_token_blocks(rows, tokenizer, args.sequence_length)
    gate = heal.verify_cuda_gate(args.admitted_receipt, args.admitted_receipt_sha256, "cuda:0")
    import torch
    if torch.cuda.device_count() != 1:
        raise ValueError("launch must expose exactly the one admitted physical GPU UUID")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda:0")
    gate = heal.verify_cuda_gate(args.admitted_receipt, args.admitted_receipt_sha256, "cuda:0")
    from transformers import Adafactor, AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        str(args.model_dir), local_files_only=True, torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True, device_map="cuda:0")
    if model.__class__.__name__ != "Lfm2MoeForCausalLM":
        raise ValueError(f"unexpected loaded architecture class {model.__class__.__name__}")
    if tuple(model.get_input_embeddings().weight.shape) != (16_384, 2048):
        raise ValueError("loaded transplanted model has an unexpected vocabulary table shape")
    if model.get_input_embeddings().weight.device != device:
        raise ValueError("tied vocabulary table is not on the admitted device")
    embedding_weight, trainable_params = v1.enable_only_tied_vocab_parameter(model)
    if trainable_params != 33_554_432:
        raise ValueError("trainable parameter count differs from the expected tied 16K table")
    if not getattr(model, "supports_gradient_checkpointing", False):
        raise ValueError("loaded model does not support gradient checkpointing")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    # No trunk updates are enabled; eval mode also prevents dropout from making
    # the fixed-table comparison needlessly stochastic.
    model.eval()
    initial_weight = embedding_weight.detach().clone()
    optimizer = Adafactor([embedding_weight], lr=args.learning_rate,
                          scale_parameter=False, relative_step=False,
                          warmup_init=False, weight_decay=0.0)
    randomizer = random.Random(args.seed)
    order = list(range(len(blocks)))
    randomizer.shuffle(order)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    args.output.mkdir(parents=False, exist_ok=False)
    progress_path = args.output / "progress.jsonl"
    losses: list[float] = []
    step_seconds: list[float] = []
    input_exposures = target_exposures = source_bytes = eos_exposures = 0
    progress_started = time.perf_counter()
    with progress_path.open("x", encoding="utf-8", newline="\n") as progress:
        for step in range(args.max_steps):
            if step and step % len(order) == 0:
                randomizer.shuffle(order)
            block = blocks[order[step % len(order)]]
            ids = torch.tensor([block["input_ids"]], dtype=torch.long, device=device)
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            started = time.perf_counter()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                output = model(input_ids=ids, attention_mask=torch.ones_like(ids),
                               labels=ids, use_cache=False)
                loss = output.loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"nonfinite loss at step {step + 1}")
            loss.backward()
            grad = embedding_weight.grad
            if grad is None or not torch.isfinite(grad).all():
                raise FloatingPointError(f"missing or nonfinite tied-table gradient at step {step + 1}")
            grad_norm = float(torch.nn.utils.clip_grad_norm_([embedding_weight], args.grad_clip).item())
            before_step = embedding_weight.detach().clone()
            optimizer.step()
            projection = project_row_trust_region(embedding_weight, initial_weight,
                                                  args.row_relative_cap)
            with torch.no_grad():
                update_l2 = float((embedding_weight.float() - before_step.float()).norm().item())
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            loss_value = float(loss.detach().float().item())
            losses.append(loss_value)
            step_seconds.append(elapsed)
            input_exposures += len(block["input_ids"])
            target_exposures += block["target_tokens"]
            source_bytes += block["source_span_utf8_bytes"]
            eos_exposures += block["eos_target_tokens"]
            progress.write(json.dumps({
                "label": LABEL, "step": step + 1,
                "loss_nats_per_target_token": loss_value, "step_seconds": elapsed,
                "input_tokens": len(block["input_ids"]),
                "target_tokens": block["target_tokens"],
                "eos_target_tokens": block["eos_target_tokens"],
                "source_utf8_context_span_bytes": block["source_span_utf8_bytes"],
                "preclip_gradient_l2": grad_norm, "embedding_update_l2": update_l2,
                **projection,
            }, sort_keys=True) + "\n")
            progress.flush()

    torch.cuda.synchronize()
    elapsed_total = time.perf_counter() - progress_started
    peak_allocated = int(torch.cuda.max_memory_allocated(device))
    peak_reserved = int(torch.cuda.max_memory_reserved(device))
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    model.eval()
    final_rows = project_row_trust_region  # keep symbol referenced in pinned run metadata below
    del final_rows
    from safetensors.torch import save_file
    overlay_path = args.output / "tied_vocab_embedding.safetensors"
    save_file({"tied_vocab_embedding.weight": embedding_weight.detach().to("cpu").contiguous()},
              str(overlay_path), metadata={"label": LABEL, "format": SCHEMA})
    shutil_tokenizer = args.output / "tokenizer.json"
    shutil_tokenizer.write_bytes(args.tokenizer_json.read_bytes())
    tokenizer_config = args.model_dir / "tokenizer_config.json"
    if tokenizer_config.is_file() and not tokenizer_config.is_symlink():
        (args.output / "tokenizer_config.json").write_bytes(tokenizer_config.read_bytes())
    summary = {
        "schema": SCHEMA, "label": LABEL, "evidence": "HOST / UNCLEAN",
        "candidate_version": "v2-eos-overlap-trust-region-20261030",
        "model_id": heal.SOURCE_MODEL_ID, "source_revision": heal.SOURCE_REVISION,
        "base_transplant_manifest_sha256": initial_meta["manifest_sha256"],
        "base_transplant_source_weights_sha256": heal.SOURCE_WEIGHTS_SHA256,
        "target_tokenizer_sha256": TOKENIZER_SHA256,
        "train_manifest_sha256": args.train_manifest_sha256,
        "train_membership_receipt_sha256": data["train_receipt_sha256"],
        "train_role": data["data_role"], "unique_train_documents": data["selected_document_count"],
        "unique_train_utf8_bytes": data["selected_unique_utf8_bytes"],
        **block_stats,
        "training_steps": args.max_steps, "seed": args.seed,
        "sequence_length": args.sequence_length,
        "trainable_parameters": trainable_params,
        "trainable_parameter_scope": "single tied input/output vocabulary matrix; frozen trunk",
        "model_mode": "eval() with gradients on tied table; dropout disabled",
        "optimizer": "Transformers Adafactor, factored state, no weight decay",
        "learning_rate": args.learning_rate,
        "gradient_clip_norm": args.grad_clip,
        "per_row_relative_l2_trust_cap": args.row_relative_cap,
        "per_row_projection_safety_fraction": 0.9,
        "step_time_median_seconds": statistics.median(step_seconds),
        "step_time_mean_seconds": statistics.fmean(step_seconds),
        "elapsed_seconds": elapsed_total,
        "input_token_exposures": input_exposures,
        "next_token_target_exposures": target_exposures,
        "eos_target_exposures": eos_exposures,
        "source_utf8_context_span_byte_exposures": source_bytes,
        "loss_first": losses[0], "loss_last": losses[-1], "loss_min": min(losses),
        "loss_median": statistics.median(losses),
        "cuda_peak_allocated_bytes": peak_allocated,
        "cuda_peak_reserved_bytes": peak_reserved,
        "admitted_launch": gate,
        "overlay_file": overlay_path.name,
        "overlay_file_sha256": v1.sha256_file(overlay_path),
        "overlay_file_bytes": overlay_path.stat().st_size,
        "tokenizer_file_sha256": v1.sha256_file(shutil_tokenizer),
        "progress_log_sha256": v1.sha256_file(progress_path),
        "progress_log_bytes": progress_path.stat().st_size,
        "residuals": heal.RESIDUALS,
        "lockbox_access": "none; lockbox paths and receipt were not opened",
        "quality_claim": "No Stage A quality result is included; this candidate requires paired selection scoring.",
    }
    manifest_path = args.output / "healing_manifest.json"
    manifest_path.write_text(json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
                             encoding="utf-8")
    summary["healing_manifest_sha256"] = v1.sha256_file(manifest_path)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--train-root", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--train-manifest-sha256", default=TRAIN_MANIFEST_SHA256)
    parser.add_argument("--tokenizer-json", type=Path, required=True)
    parser.add_argument("--sequence-length", type=int, default=64)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261030)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LR)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--row-relative-cap", type=float, default=DEFAULT_ROW_RELATIVE_CAP)
    parser.add_argument("--admitted-receipt", type=Path)
    parser.add_argument("--admitted-receipt-sha256")
    args = parser.parse_args(argv)
    try:
        if (args.sequence_length < 2 or not math.isfinite(args.learning_rate) or
                args.learning_rate <= 0 or not math.isfinite(args.grad_clip) or args.grad_clip <= 0):
            raise ValueError("sequence length, learning rate or gradient clip is invalid")
        if args.train_manifest_sha256 != TRAIN_MANIFEST_SHA256:
            raise ValueError("training manifest pin differs from the preserved train-role candidate")
        if not args.validate_only and args.output is None:
            parser.error("--output is required for a training run")
        result = validate_only(args) if args.validate_only else run_training(args)
        print(json.dumps(result, ensure_ascii=False, sort_keys=True))
        return 0
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
