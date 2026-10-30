#!/usr/bin/env python3
"""CPU-only row-drift and token-exposure diagnosis for the preserved v1 overlay."""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
from pathlib import Path
from typing import Any

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

try:
    from . import lfm25_vocab16k_heal_train_v1 as trainer
except ImportError:
    import lfm25_vocab16k_heal_train_v1 as trainer


OLD_SEED = 20261030
OLD_STEPS = 100
OLD_SEQUENCE_LENGTH = 32
OLD_OVERLAY_SHA256 = "1a9dd9e428b88de118f7dc37c50fdaf46767dbbc3e3177d36da43ae05b2bc230"
SPECIAL_IDS = {0, 1, 16_373, 16_377, 16_378}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--overlay", type=Path, required=True)
    parser.add_argument("--train-root", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--tokenizer-json", type=Path, required=True)
    args = parser.parse_args()
    try:
        import torch
        from safetensors import safe_open
        from tokenizers import Tokenizer

        initial = trainer.validate_initial_checkpoint(args.model_dir)
        if trainer.sha256_file(args.overlay) != OLD_OVERLAY_SHA256:
            raise ValueError("preserved v1 overlay hash differs from the recorded 100-step artifact")
        data, rows = trainer.validate_train_inputs(
            args.train_manifest, args.train_root, trainer.TRAIN_MANIFEST_SHA256_1M,
            args.tokenizer_json)
        tokenizer = Tokenizer.from_file(str(args.tokenizer_json))
        blocks, block_stats = trainer.build_token_blocks(rows, tokenizer, OLD_SEQUENCE_LENGTH)
        input_counts = [0] * 16_384
        target_counts = [0] * 16_384
        for block in blocks:
            ids = block["input_ids"]
            for token_id in ids:
                input_counts[token_id] += 1
            for token_id in ids[1:]:
                target_counts[token_id] += 1
        order = list(range(len(blocks)))
        random.Random(OLD_SEED).shuffle(order)
        old_input = [0] * 16_384
        old_target = [0] * 16_384
        old_batch = blocks
        for block_index in order[:OLD_STEPS]:
            ids = old_batch[block_index]["input_ids"]
            for token_id in ids:
                old_input[token_id] += 1
            for token_id in ids[1:]:
                old_target[token_id] += 1

        weight_map_path = args.model_dir / "model.safetensors.index.json"
        weight_map = json.loads(weight_map_path.read_text(encoding="utf-8"))["weight_map"]
        input_keys = sorted(key for key in weight_map
                            if "embed_tokens" in key and key.endswith(".weight"))
        if len(input_keys) != 1:
            raise ValueError("expected exactly one transplanted input embedding tensor")
        key = input_keys[0]
        with safe_open(str(args.model_dir / weight_map[key]), framework="pt", device="cpu") as stream:
            before = stream.get_tensor(key)
        with safe_open(str(args.overlay), framework="pt", device="cpu") as stream:
            after = stream.get_tensor("tied_vocab_embedding.weight")
        if tuple(before.shape) != (16_384, 2048) or tuple(after.shape) != tuple(before.shape):
            raise ValueError("base/overlay table shape differs from the pinned 16K model")
        a, b = before.float(), after.float()
        delta = b - a
        ref_norm = a.norm(dim=1).clamp_min(1e-12)
        delta_norm = delta.norm(dim=1)
        relative = delta_norm / ref_norm
        cosine = torch.nn.functional.cosine_similarity(a, b, dim=1)

        def summary(values: list[float]) -> dict[str, float]:
            ordered = sorted(values)
            return {"min": ordered[0], "p10": ordered[int(0.10 * (len(ordered) - 1))],
                    "median": statistics.median(ordered),
                    "p90": ordered[int(0.90 * (len(ordered) - 1))],
                    "p99": ordered[int(0.99 * (len(ordered) - 1))], "max": ordered[-1]}

        relative_values = [float(x) for x in relative.tolist()]
        cosine_values = [float(x) for x in cosine.tolist()]
        token_names = [tokenizer.id_to_token(index) for index in range(16_384)]
        never_input = [i for i, count in enumerate(old_input) if count == 0]
        ever_input = [i for i, count in enumerate(old_input) if count > 0]
        special_rows = {}
        for token_id in sorted(SPECIAL_IDS):
            special_rows[str(token_id)] = {
                "token": token_names[token_id],
                "relative_l2": relative_values[token_id],
                "cosine": cosine_values[token_id],
                "full_train_input_count": input_counts[token_id],
                "full_train_target_count": target_counts[token_id],
                "old_100_step_input_count": old_input[token_id],
                "old_100_step_target_count": old_target[token_id],
            }
        worst = sorted(range(16_384), key=lambda i: relative_values[i], reverse=True)[:20]
        result: dict[str, Any] = {
            "schema": "tensor64-lfm25-vocab16k-overlay-exposure-diagnosis-v1",
            "label": "UNCLEAN", "evidence": "HOST CPU; no model forward or GPU inference",
            "base_transplant_manifest_sha256": initial["manifest_sha256"],
            "train_manifest_sha256": trainer.TRAIN_MANIFEST_SHA256_1M,
            "train_role": data["data_role"],
            "train_documents": data["selected_document_count"],
            "train_utf8_bytes": data["selected_unique_utf8_bytes"],
            "old_training_recipe": {"steps": OLD_STEPS, "sequence_length": OLD_SEQUENCE_LENGTH,
                                    "seed": OLD_SEED, "learning_rate": 1e-3,
                                    "target_positions": sum(old_target),
                                    "input_exposures": sum(old_input),
                                    "blocks_available": len(blocks), **block_stats},
            "old_overlay_sha256": OLD_OVERLAY_SHA256,
            "row_relative_l2_change": summary(relative_values),
            "row_cosine": summary(cosine_values),
            "old_100_step_input_exposures_by_row": {
                "rows_never_input_exposed": len(never_input),
                "median_relative_l2_never_input_exposed": (statistics.median(relative_values[i] for i in never_input)
                                                            if never_input else None),
                "median_relative_l2_input_exposed": (statistics.median(relative_values[i] for i in ever_input)
                                                      if ever_input else None),
                "max_relative_l2_never_input_exposed": (max(relative_values[i] for i in never_input)
                                                         if never_input else None),
                "median_old_input_count_when_exposed": (statistics.median(old_input[i] for i in ever_input)
                                                        if ever_input else None),
            },
            "special_rows": special_rows,
            "worst_rows": [{"id": i, "token": token_names[i],
                            "relative_l2": relative_values[i], "cosine": cosine_values[i],
                            "full_train_input_count": input_counts[i],
                            "old_100_step_input_count": old_input[i],
                            "old_100_step_target_count": old_target[i]} for i in worst],
            "interpretation_limit": "Rows absent from the 100-step input blocks can still receive dense tied-output softmax gradients; without saved per-path gradients this diagnoses broad drift but does not isolate its causal share.",
            "lockbox_access": "none; only the verified train-role manifest and files were read",
            "residuals": trainer.RESIDUALS,
        }
        print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
        return 0
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
