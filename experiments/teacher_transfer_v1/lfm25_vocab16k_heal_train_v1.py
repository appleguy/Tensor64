#!/usr/bin/env python3
"""Bounded train-role vocabulary healing for the transplanted LFM2.5-8B Base.

This updates only the tied 16K vocabulary matrix. The immutable transplant
checkpoint supplies the frozen trunk; output is a hash-pinned embedding overlay
that can be reapplied to that exact base. Training and model loading require a
fresh SCO-266 admitted-launch receipt and matching current WRX lease.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import shutil
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Sequence

try:
    from . import lfm25_base_vocab16k_heal_v1 as heal
except ImportError:  # direct script invocation on WRX
    import lfm25_base_vocab16k_heal_v1 as heal


LABEL = "UNCLEAN"
SCHEMA = "tensor64-lfm25-vocab16k-healing-overlay-v1"
TRAIN_MANIFEST_SCHEMA = "tensor64-lfm25-vocab16k-train-manifest-v1"
TRAIN_MANIFEST_SHA256_1M = "4e3fa4b643be582f7a2cbb1d065b4c7ca4e6aaa7559a3d3229a3852a969e0011"
TRANSPLANT_MANIFEST_SHA256 = "d325b3978332a2cc057c818232ceaffeafcf21852c4f92bac3900a6348f54836"
TARGET_TOKENIZER_SHA256 = "893dc5871adad81eb4b9526b652e7b4b24043a2e95a47e72cfdbddafee0cf356"
EXPECTED_TRAIN_RECEIPT_SHA256 = "a0927c91cc72c7d3a636edcf10b8a6ee381cfd591d98db8e25ea42f2a80ddd8a"
TRAIN_PATH_PREFIX = "items/"
RESIDUALS = heal.RESIDUALS


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_json(path: Path, description: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{description} is not readable UTF-8 JSON") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{description} must be a JSON object")
    return value


def validate_initial_checkpoint(model_dir: Path) -> dict[str, Any]:
    if model_dir.is_symlink() or not model_dir.is_dir():
        raise ValueError("initial model directory must exist and may not be a symlink")
    manifest_path = model_dir / "lfm25_base_vocab16k_manifest_v1.json"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise ValueError("initial transplant manifest is missing or is a symlink")
    manifest_sha = sha256_file(manifest_path)
    if manifest_sha != TRANSPLANT_MANIFEST_SHA256:
        raise ValueError("initial transplant manifest hash differs from the verified 8B proof")
    manifest = _read_json(manifest_path, "initial transplant manifest")
    for key, expected in {
        "schema": "tensor64-lfm25-base-vocab16k-transplant-v1",
        "label": LABEL,
        "model_id": heal.SOURCE_MODEL_ID,
        "source_revision": heal.SOURCE_REVISION,
        "source_weights_sha256": heal.SOURCE_WEIGHTS_SHA256,
        "tokenizer_sha256": TARGET_TOKENIZER_SHA256,
        "tokenizer_effective_vocab_size": 16_384,
        "tied_embedding": True,
    }.items():
        if manifest.get(key) != expected:
            raise ValueError(f"initial transplant manifest has unexpected {key}")
    outputs = manifest.get("output_files")
    if not isinstance(outputs, dict) or not outputs:
        raise ValueError("initial transplant manifest has no output-file hashes")
    for name, expected in outputs.items():
        if (not isinstance(name, str) or Path(name).name != name or
                not isinstance(expected, dict)):
            raise ValueError("initial transplant manifest has an unsafe output-file entry")
        file_path = model_dir / name
        if file_path.is_symlink() or not file_path.is_file():
            raise ValueError(f"initial transplant output is missing or a symlink: {name}")
        if file_path.stat().st_size != expected.get("bytes"):
            raise ValueError(f"initial transplant output byte length mismatch: {name}")
        if sha256_file(file_path) != expected.get("sha256"):
            raise ValueError(f"initial transplant output hash mismatch: {name}")
    return {"manifest": manifest, "manifest_path": manifest_path,
            "manifest_sha256": manifest_sha, "output_files": outputs}


def validate_train_inputs(manifest_path: Path, train_root: Path,
                          expected_manifest_sha256: str,
                          tokenizer_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise ValueError("train manifest must be an existing, non-symlink file")
    if sha256_file(manifest_path) != expected_manifest_sha256:
        raise ValueError("train manifest hash differs from the pinned data receipt")
    manifest = _read_json(manifest_path, "train manifest")
    if (manifest.get("schema") != TRAIN_MANIFEST_SCHEMA or
            manifest.get("label") != LABEL or manifest.get("data_role") != "train"):
        raise ValueError("training input must be an UNCLEAN train-role manifest")
    if manifest.get("train_receipt_sha256") != EXPECTED_TRAIN_RECEIPT_SHA256:
        raise ValueError("train manifest references an unrecognized membership receipt")
    if manifest.get("target_tokenizer_sha256") != TARGET_TOKENIZER_SHA256:
        raise ValueError("train manifest target tokenizer differs from the 16K model")
    if not str(manifest.get("lockbox_access", "")).startswith("none"):
        raise ValueError("train manifest does not attest lockbox exclusion")
    if train_root.is_symlink() or not train_root.is_dir():
        raise ValueError("staged train root must exist and may not be a symlink")
    if tokenizer_path.is_symlink() or not tokenizer_path.is_file():
        raise ValueError("target tokenizer must exist and may not be a symlink")
    if sha256_file(tokenizer_path) != TARGET_TOKENIZER_SHA256:
        raise ValueError("target tokenizer hash differs from the selected 16K tokenizer")

    selected = manifest.get("selected_documents")
    if not isinstance(selected, list) or not selected:
        raise ValueError("train manifest has no selected documents")
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    total_bytes = 0
    resolved_root = train_root.resolve(strict=True)
    for row in selected:
        if not isinstance(row, dict):
            raise ValueError("selected train document must be an object")
        relative = row.get("normalized_path")
        item_key = row.get("item_key_sha256")
        content_sha = row.get("normalized_sha256")
        size = row.get("utf8_bytes")
        if (not isinstance(relative, str) or not relative.startswith(TRAIN_PATH_PREFIX) or
                ".." in Path(relative).parts or not relative.endswith(".normalized") or
                "lockbox" in relative.lower()):
            raise ValueError("train manifest has a non-train or unsafe item path")
        if not isinstance(item_key, str) or item_key in seen:
            raise ValueError("train manifest contains a duplicate or missing item key")
        seen.add(item_key)
        if (not isinstance(content_sha, str) or len(content_sha) != 64 or
                any(c not in "0123456789abcdef" for c in content_sha)):
            raise ValueError("train manifest has a malformed item content hash")
        if type(size) is not int or size < 0:
            raise ValueError("train manifest has an invalid item byte count")
        item_path = train_root / relative
        if item_path.is_symlink() or not item_path.is_file():
            raise ValueError(f"selected train item is missing or a symlink: {relative}")
        if not item_path.resolve(strict=True).is_relative_to(resolved_root):
            raise ValueError("selected train item escapes the staged train root")
        data = item_path.read_bytes()
        if len(data) != size or hashlib.sha256(data).hexdigest() != content_sha:
            raise ValueError(f"selected train item differs from its pinned hash: {relative}")
        try:
            text = data.decode("utf-8", errors="strict")
        except UnicodeDecodeError as exc:
            raise ValueError(f"selected train item is not valid UTF-8: {relative}") from exc
        rows.append({"item_key_sha256": item_key, "relative_path": relative,
                     "content_sha256": content_sha, "utf8_bytes": size,
                     "text": text})
        total_bytes += size
    if total_bytes != manifest.get("selected_unique_utf8_bytes"):
        raise ValueError("verified train item byte total differs from the manifest")
    return manifest, rows


def _char_to_byte_offsets(text: str) -> list[int]:
    offsets = [0]
    total = 0
    for char in text:
        total += len(char.encode("utf-8"))
        offsets.append(total)
    return offsets


def build_token_blocks(train_rows: Iterable[dict[str, Any]], tokenizer: Any,
                       sequence_length: int) -> tuple[list[dict[str, Any]], dict[str, int]]:
    if sequence_length < 2:
        raise ValueError("sequence length must be at least 2 for next-token learning")
    blocks: list[dict[str, Any]] = []
    total_tokens = 0
    skipped_short_tokens = 0
    for row in train_rows:
        text = row["text"]
        encoding = tokenizer.encode(text, add_special_tokens=False)
        ids, offsets = list(encoding.ids), list(encoding.offsets)
        if len(ids) != len(offsets):
            raise ValueError("tokenizer returned different ID and offset counts")
        if any(type(token_id) is not int or not 0 <= token_id < 16_384 for token_id in ids):
            raise ValueError("train text encoded to an ID outside the resized vocabulary")
        byte_offsets = _char_to_byte_offsets(text)
        for start in range(0, len(ids), sequence_length):
            end = min(start + sequence_length, len(ids))
            chunk = ids[start:end]
            if len(chunk) < 2:
                skipped_short_tokens += len(chunk)
                continue
            spans = [(a, b) for a, b in offsets[start:end] if 0 <= a < b <= len(text)]
            if not spans:
                raise ValueError("tokenizer emitted no source-byte spans for a training block")
            start_char = min(a for a, _ in spans)
            end_char = max(b for _, b in spans)
            blocks.append({
                "input_ids": chunk,
                "target_tokens": len(chunk) - 1,
                "source_span_utf8_bytes": byte_offsets[end_char] - byte_offsets[start_char],
            })
            total_tokens += len(chunk)
    if not blocks:
        raise ValueError("train manifest produced no next-token blocks")
    stats = {"input_tokens": total_tokens, "blocks": len(blocks),
             "skipped_short_context_tokens": skipped_short_tokens,
             "target_tokens_per_epoch": sum(block["target_tokens"] for block in blocks),
             "context_span_utf8_bytes_per_epoch": sum(block["source_span_utf8_bytes"] for block in blocks)}
    return blocks, stats


def enable_only_tied_vocab_parameter(model: Any) -> tuple[Any, int]:
    """Freeze the trunk and train the single shared input/output table."""
    model.requires_grad_(False)
    input_embeddings = model.get_input_embeddings()
    output_embeddings = model.get_output_embeddings()
    input_weight, output_weight = input_embeddings.weight, output_embeddings.weight
    same_storage = (input_weight is output_weight or
                    (input_weight.device == output_weight.device and
                     input_weight.data_ptr() == output_weight.data_ptr()))
    if not same_storage or tuple(input_weight.shape) != (16_384, 2048):
        raise ValueError("input/output embeddings are not the expected tied 16K table")
    if not getattr(model.config, "tie_word_embeddings", False):
        raise ValueError("model config does not declare tied embeddings")
    input_weight.requires_grad_(True)
    trainable_by_identity = {id(parameter): parameter for parameter in model.parameters()
                             if parameter.requires_grad}
    trainable = list(trainable_by_identity.values())
    if len(trainable) != 1 or trainable[0] is not input_weight:
        raise ValueError("expected exactly one unique trainable tied vocabulary parameter")
    return input_weight, input_weight.numel()


def apply_embedding_overlay(model: Any, overlay_weight: Any) -> None:
    input_weight = model.get_input_embeddings().weight
    output_weight = model.get_output_embeddings().weight
    same_storage = (input_weight is output_weight or
                    (input_weight.device == output_weight.device and
                     input_weight.data_ptr() == output_weight.data_ptr()))
    if not same_storage or tuple(input_weight.shape) != tuple(overlay_weight.shape):
        raise ValueError("overlay shape or tied embedding identity differs from the base model")
    if not getattr(model.config, "tie_word_embeddings", False):
        raise ValueError("base model does not declare tied embeddings")
    import torch
    with torch.no_grad():
        input_weight.copy_(overlay_weight.to(device=input_weight.device, dtype=input_weight.dtype))


def _write_json(path: Path, value: dict[str, Any]) -> str:
    data = (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def run_training(args: argparse.Namespace) -> dict[str, Any]:
    gate = heal.verify_cuda_gate(args.admitted_receipt, args.admitted_receipt_sha256,
                                 "cuda:0")
    initial = validate_initial_checkpoint(args.model_dir)
    data, rows = validate_train_inputs(args.train_manifest, args.train_root,
                                       args.train_manifest_sha256, args.tokenizer_json)
    if args.max_steps < 0:
        raise ValueError("max steps must be zero (one pass) or a positive count")
    if args.max_steps > 0 and args.max_steps < 100:
        raise ValueError("the first engineering run must have at least 100 steps")
    if args.seed < 0:
        raise ValueError("seed must be nonnegative")
    if args.output.exists() or args.output.is_symlink():
        raise FileExistsError("healing output path is create-only")
    if not args.output.parent.is_dir() or args.output.parent.is_symlink():
        raise ValueError("healing output parent must exist and may not be a symlink")

    # Hashing the frozen base and reading the selected data are CPU-only. Recheck
    # the time-limited admission and current lease immediately before model load.
    gate = heal.verify_cuda_gate(args.admitted_receipt, args.admitted_receipt_sha256,
                                 "cuda:0")
    import torch
    if torch.cuda.device_count() != 1:
        raise ValueError("launch must expose exactly the one admitted physical GPU UUID")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda:0")
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(args.tokenizer_json))
    if tokenizer.get_vocab_size(with_added_tokens=True) != 16_384:
        raise ValueError("runtime tokenizer does not have exactly 16,384 effective IDs")
    blocks, block_stats = build_token_blocks(rows, tokenizer, args.sequence_length)

    # The admitted receipt is checked again after CUDA initialization and just
    # before loading the frozen 8B model weights.
    gate = heal.verify_cuda_gate(args.admitted_receipt, args.admitted_receipt_sha256,
                                 "cuda:0")
    from transformers import Adafactor, AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        str(args.model_dir), local_files_only=True, torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True, device_map="cuda:0")
    if model.__class__.__name__ != "Lfm2MoeForCausalLM":
        raise ValueError(f"unexpected loaded architecture class {model.__class__.__name__}")
    if tuple(model.get_input_embeddings().weight.shape) != (16_384, 2048):
        raise ValueError("loaded transplanted model has an unexpected vocabulary table shape")
    if model.get_input_embeddings().weight.device != device:
        raise ValueError("the tied vocabulary table is not on the admitted device")
    embedding_weight, trainable_params = enable_only_tied_vocab_parameter(model)
    if trainable_params != 33_554_432:
        raise ValueError("trainable parameter count differs from the expected tied 16K table")
    if not getattr(model, "supports_gradient_checkpointing", False):
        raise ValueError("the loaded model does not support gradient checkpointing")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.train()
    optimizer = Adafactor([embedding_weight], lr=args.learning_rate,
                          scale_parameter=False, relative_step=False,
                          warmup_init=False, weight_decay=0.0)
    optimizer.zero_grad(set_to_none=True)
    randomizer = random.Random(args.seed)
    order = list(range(len(blocks)))
    randomizer.shuffle(order)
    steps = len(blocks) if args.max_steps == 0 else args.max_steps
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    step_seconds: list[float] = []
    losses: list[float] = []
    exposure_tokens = 0
    exposure_target_tokens = 0
    exposure_utf8_span_bytes = 0
    progress_path = args.output / "progress.jsonl"
    args.output.mkdir(parents=False, exist_ok=False)
    with progress_path.open("x", encoding="utf-8", newline="\n") as progress:
        for step in range(steps):
            if step and step % len(order) == 0:
                randomizer.shuffle(order)
            block = blocks[order[step % len(order)]]
            ids = torch.tensor([block["input_ids"]], dtype=torch.long, device=device)
            mask = torch.ones_like(ids)
            target_count = block["target_tokens"]
            optimizer.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            step_start = time.perf_counter()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                output = model(input_ids=ids, attention_mask=mask, labels=ids,
                               use_cache=False)
                loss = output.loss
            if not torch.isfinite(loss):
                raise FloatingPointError(f"nonfinite training loss at step {step + 1}")
            loss.backward()
            if embedding_weight.grad is None or not torch.isfinite(embedding_weight.grad).all():
                raise FloatingPointError(f"missing or nonfinite tied-table gradient at step {step + 1}")
            torch.nn.utils.clip_grad_norm_([embedding_weight], args.grad_clip)
            optimizer.step()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - step_start
            loss_value = float(loss.detach().float().item())
            losses.append(loss_value)
            step_seconds.append(elapsed)
            exposure_tokens += len(block["input_ids"])
            exposure_target_tokens += target_count
            exposure_utf8_span_bytes += block["source_span_utf8_bytes"]
            progress.write(json.dumps({
                "label": LABEL, "step": step + 1, "loss_nats_per_target_token": loss_value,
                "step_seconds": elapsed, "input_tokens": len(block["input_ids"]),
                "target_tokens": target_count,
                "source_utf8_context_span_bytes": block["source_span_utf8_bytes"],
            }, sort_keys=True) + "\n")
            progress.flush()

    torch.cuda.synchronize()
    elapsed_total = time.perf_counter() - started
    allocated = int(torch.cuda.max_memory_allocated(device))
    reserved = int(torch.cuda.max_memory_reserved(device))
    model.gradient_checkpointing_disable()
    model.config.use_cache = True
    model.eval()
    from safetensors.torch import save_file
    overlay_path = args.output / "tied_vocab_embedding.safetensors"
    save_file({"tied_vocab_embedding.weight": embedding_weight.detach().to("cpu").contiguous()},
              str(overlay_path), metadata={"label": LABEL, "format": SCHEMA})
    shutil.copyfile(args.tokenizer_json, args.output / "tokenizer.json")
    tokenizer_config = args.model_dir / "tokenizer_config.json"
    if tokenizer_config.is_file() and not tokenizer_config.is_symlink():
        shutil.copyfile(tokenizer_config, args.output / "tokenizer_config.json")
    summary = {
        "schema": SCHEMA,
        "label": LABEL,
        "evidence": "HOST / UNCLEAN",
        "model_id": heal.SOURCE_MODEL_ID,
        "source_revision": heal.SOURCE_REVISION,
        "base_transplant_manifest_sha256": initial["manifest_sha256"],
        "base_transplant_source_weights_sha256": heal.SOURCE_WEIGHTS_SHA256,
        "target_tokenizer_sha256": TARGET_TOKENIZER_SHA256,
        "train_manifest_sha256": args.train_manifest_sha256,
        "train_membership_receipt_sha256": data["train_receipt_sha256"],
        "train_role": data["data_role"],
        "unique_train_documents": data["selected_document_count"],
        "unique_train_utf8_bytes": data["selected_unique_utf8_bytes"],
        "tokenizer_input_tokens_per_epoch": block_stats["input_tokens"],
        "target_tokens_per_epoch": block_stats["target_tokens_per_epoch"],
        "training_context_span_utf8_bytes_per_epoch": block_stats["context_span_utf8_bytes_per_epoch"],
        "training_steps": steps,
        "seed": args.seed,
        "sequence_length": args.sequence_length,
        "trainable_parameters": trainable_params,
        "trainable_parameter_scope": "single tied input/output vocabulary matrix; all trunk parameters frozen",
        "optimizer": "Transformers Adafactor, factored state, no weight decay",
        "learning_rate": args.learning_rate,
        "gradient_checkpointing": True,
        "gradient_clip_norm": args.grad_clip,
        "step_time_median_seconds": statistics.median(step_seconds),
        "step_time_mean_seconds": statistics.fmean(step_seconds),
        "elapsed_seconds": elapsed_total,
        "input_token_exposures": exposure_tokens,
        "next_token_target_exposures": exposure_target_tokens,
        "source_utf8_context_span_byte_exposures": exposure_utf8_span_bytes,
        "loss_first": losses[0],
        "loss_last": losses[-1],
        "loss_min": min(losses),
        "cuda_peak_allocated_bytes": allocated,
        "cuda_peak_reserved_bytes": reserved,
        "admitted_launch": gate,
        "overlay_file": overlay_path.name,
        "overlay_file_sha256": sha256_file(overlay_path),
        "overlay_file_bytes": overlay_path.stat().st_size,
        "residuals": RESIDUALS,
        "lockbox_access": "none; lockbox paths and receipt were not opened",
        "quality_claim": "No heldout byte loss, Stage A/B score, teacher soft-label quality, or student quality result was measured.",
    }
    summary["tokenizer_file_sha256"] = sha256_file(args.output / "tokenizer.json")
    if (args.output / "tokenizer_config.json").is_file():
        summary["tokenizer_config_sha256"] = sha256_file(args.output / "tokenizer_config.json")
    summary["progress_log_sha256"] = sha256_file(progress_path)
    summary["progress_log_bytes"] = progress_path.stat().st_size
    summary_path = args.output / "healing_manifest.json"
    summary["healing_manifest_sha256"] = _write_json(summary_path, summary)
    return summary


def validate_only(args: argparse.Namespace) -> dict[str, Any]:
    initial = validate_initial_checkpoint(args.model_dir)
    data, rows = validate_train_inputs(args.train_manifest, args.train_root,
                                       args.train_manifest_sha256, args.tokenizer_json)
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(args.tokenizer_json))
    blocks, stats = build_token_blocks(rows, tokenizer, args.sequence_length)
    return {
        "label": LABEL, "base_transplant_manifest_sha256": initial["manifest_sha256"],
        "train_manifest_sha256": args.train_manifest_sha256,
        "train_receipt_sha256": data["train_receipt_sha256"],
        "train_role": data["data_role"],
        "train_documents": data["selected_document_count"],
        "train_utf8_bytes": data["selected_unique_utf8_bytes"],
        "target_tokenizer_sha256": TARGET_TOKENIZER_SHA256,
        "token_blocks": len(blocks), **stats,
        "lockbox_access": "none; lockbox paths and receipt were not opened",
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--train-root", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--train-manifest-sha256", required=True)
    parser.add_argument("--tokenizer-json", type=Path, required=True)
    parser.add_argument("--sequence-length", type=int, default=32)
    parser.add_argument("--validate-only", action="store_true",
                        help="verify all pins and create token blocks without loading model weights")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-steps", type=int, default=100,
                        help="100+ for a bounded run; 0 means one pass over all train blocks")
    parser.add_argument("--seed", type=int, default=20261030)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--admitted-receipt", type=Path)
    parser.add_argument("--admitted-receipt-sha256")
    args = parser.parse_args(argv)
    try:
        if args.sequence_length < 2 or not math.isfinite(args.learning_rate) or args.learning_rate <= 0:
            raise ValueError("invalid sequence length or learning rate")
        if args.validate_only:
            result = validate_only(args)
        else:
            if args.output is None:
                parser.error("--output is required for training")
            if args.max_steps < 100 and args.max_steps != 0:
                raise ValueError("the first engineering run must contain at least 100 steps")
            result = run_training(args)
        print(json.dumps(result, ensure_ascii=False, sort_keys=True))
        return 0
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
