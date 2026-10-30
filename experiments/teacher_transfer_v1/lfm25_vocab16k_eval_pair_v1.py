#!/usr/bin/env python3
"""Pack the authorized Stage A panel and compare the 16K teacher before/after healing.

HOST / UNCLEAN. The packer reads only train/selection membership receipts and
selection normalized text. The scorer only accepts the selection role; it never
opens Stage B or the lockbox role.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
import sys
import time
import zipfile
from pathlib import Path
from typing import Any, Sequence

try:
    from . import lfm25_base_vocab16k_heal_v1 as heal
    from . import lfm25_vocab16k_heal_train_v1 as trainer
except ImportError:  # direct script invocation on WRX
    import lfm25_base_vocab16k_heal_v1 as heal
    import lfm25_vocab16k_heal_train_v1 as trainer


SCHEMA = "tensor64-lfm25-vocab16k-eval-panel-v1"
LABEL = "UNCLEAN"
ROLE_SCHEMA = "t64-split-membership-v1"
SELECTION_RECEIPT_SHA256 = "df599803330f550124a63375861830755ec31603d443a48626036caf837a3ddd"
TRAIN_RECEIPT_SHA256 = "a0927c91cc72c7d3a636edcf10b8a6ee381cfd591d98db8e25ea42f2a80ddd8a"
TRAIN_MANIFEST_SHA256 = "4e3fa4b643be582f7a2cbb1d065b4c7ca4e6aaa7559a3d3229a3852a969e0011"
TRAIN_TRANSPLANT_MANIFEST_SHA256 = "d325b3978332a2cc057c818232ceaffeafcf21852c4f92bac3900a6348f54836"
HEALING_MANIFEST_SHA256 = "813327097be680175264d3ebc94dd48c3b1b3d7f4733c2211e56883ea459720f"
HEALING_OVERLAY_SHA256 = "1a9dd9e428b88de118f7dc37c50fdaf46767dbbc3e3177d36da43ae05b2bc230"
TOKENIZER_SHA256 = "893dc5871adad81eb4b9526b652e7b4b24043a2e95a47e72cfdbddafee0cf356"
NORMALIZED_RE = re.compile(r"items/[0-9]{6}\.normalized\Z")
EXPECTED_SELECTION_DOCUMENTS = 499
EXPECTED_SELECTION_BYTES = 2_588_362
LN2 = math.log(2.0)


def sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_receipt(path: Path, expected_sha: str, role: str) -> dict[str, Any]:
    if path.is_symlink() or not path.is_file() or sha256_file(path) != expected_sha:
        raise ValueError(f"{role} role receipt is missing, linked, or has the wrong hash")
    try:
        receipt = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"{role} role receipt is not valid UTF-8 JSON") from exc
    if (not isinstance(receipt, dict) or receipt.get("schema_version") != ROLE_SCHEMA or
            receipt.get("role") != role or
            not str(receipt.get("data_integrity_label", "")).startswith("UNCLEAN")):
        raise ValueError(f"role receipt is not the pinned UNCLEAN {role} role")
    items = receipt.get("items")
    if not isinstance(items, list):
        raise ValueError(f"{role} role receipt has no item list")
    return receipt


def build_panel_manifest(selection_root: Path, selection_receipt_path: Path,
                         train_receipt_path: Path, train_manifest_path: Path) -> dict[str, Any]:
    """Validate all Stage A text and recompute train/selection item disjointness."""
    if selection_root.is_symlink() or not selection_root.is_dir():
        raise ValueError("selection root must be an existing non-symlink directory")
    if (train_manifest_path.is_symlink() or not train_manifest_path.is_file() or
            sha256_file(train_manifest_path) != TRAIN_MANIFEST_SHA256):
        raise ValueError("train data manifest differs from the 1M-byte training receipt")
    train_manifest = json.loads(train_manifest_path.read_text(encoding="utf-8"))
    if (train_manifest.get("schema") != trainer.TRAIN_MANIFEST_SCHEMA or
            train_manifest.get("data_role") != "train" or train_manifest.get("label") != LABEL or
            train_manifest.get("train_receipt_sha256") != TRAIN_RECEIPT_SHA256):
        raise ValueError("pinned training manifest does not bind the expected train role")

    train_receipt = _read_receipt(train_receipt_path, TRAIN_RECEIPT_SHA256, "train")
    selection = _read_receipt(selection_receipt_path, SELECTION_RECEIPT_SHA256, "selection")
    if len(train_receipt["items"]) != 218_963 or len(selection["items"]) != EXPECTED_SELECTION_DOCUMENTS:
        raise ValueError("pinned train/selection membership counts changed")
    train_keys: set[str] = set()
    train_contents: set[str] = set()
    for row in train_receipt["items"]:
        key, content = row.get("item_key_sha256"), row.get("normalized_sha256")
        if not isinstance(key, str) or not isinstance(content, str):
            raise ValueError("malformed train membership row")
        train_keys.add(key)
        train_contents.add(content)
    if len(train_keys) != len(train_receipt["items"]) or len(train_contents) != len(train_receipt["items"]):
        raise ValueError("train role contains duplicate keys or normalized content")
    panel_rows: list[dict[str, Any]] = []
    selection_keys: set[str] = set()
    selection_contents: set[str] = set()
    total_bytes = 0
    for row in selection["items"]:
        relative, key, content = (row.get("normalized_path"), row.get("item_key_sha256"),
                                  row.get("normalized_sha256"))
        if (not isinstance(relative, str) or not NORMALIZED_RE.fullmatch(relative) or
                "lockbox" in relative.lower()):
            raise ValueError("selection receipt has a non-normalized or unsafe path")
        if not isinstance(key, str) or len(key) != 64 or not isinstance(content, str) or len(content) != 64:
            raise ValueError("selection receipt has a malformed membership digest")
        if key in selection_keys or content in selection_contents:
            raise ValueError("selection role contains duplicate items or normalized content")
        selection_keys.add(key)
        selection_contents.add(content)
        path = selection_root / relative
        if path.is_symlink() or not path.is_file() or not path.resolve(strict=True).is_relative_to(selection_root.resolve(strict=True)):
            raise ValueError("selection normalized text is missing, linked, or escapes its root")
        raw = path.read_bytes()
        raw.decode("utf-8", errors="strict")
        if sha256_bytes(raw) != content:
            raise ValueError("selection normalized text differs from its pinned receipt")
        panel_rows.append({"item_key_sha256": key, "normalized_path": relative,
                           "normalized_sha256": content, "utf8_bytes": len(raw)})
        total_bytes += len(raw)
    if (len(selection_keys) != len(selection["items"]) or
            len(selection_contents) != len(selection["items"])):
        raise ValueError("selection role contains duplicate keys or normalized content")
    if train_keys & selection_keys or train_contents & selection_contents:
        raise ValueError("train and selection memberships are not pairwise disjoint")
    if total_bytes != EXPECTED_SELECTION_BYTES:
        raise ValueError("selection panel byte total differs from its pinned report")
    return {
        "schema": SCHEMA, "label": LABEL, "data_role": "selection",
        "role_receipt_schema": ROLE_SCHEMA,
        "selection_receipt_sha256": SELECTION_RECEIPT_SHA256,
        "train_receipt_sha256": TRAIN_RECEIPT_SHA256,
        "train_manifest_sha256": TRAIN_MANIFEST_SHA256,
        "train_transplant_manifest_sha256": TRAIN_TRANSPLANT_MANIFEST_SHA256,
        "target_tokenizer_sha256": TOKENIZER_SHA256,
        "documents": len(panel_rows), "unique_utf8_bytes": total_bytes,
        "split_check": {"left_role": "train", "right_role": "selection",
                        "train_items": len(train_keys), "selection_items": len(selection_keys),
                        "item_key_overlap_count": 0, "normalized_content_overlap_count": 0},
        "lockbox_access": "none; no lockbox receipt, path, or content was opened",
        "residuals": heal.RESIDUALS,
        "documents_manifest": panel_rows,
    }


def write_panel_bundle(manifest: dict[str, Any], selection_root: Path,
                       output_manifest: Path, output_bundle: Path) -> tuple[str, str]:
    for path in (output_manifest, output_bundle):
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"evaluation output is create-only: {path}")
        if not path.parent.is_dir() or path.parent.is_symlink():
            raise ValueError("evaluation output parent must exist and may not be a symlink")
    manifest_bytes = (json.dumps(manifest, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    files: list[tuple[str, bytes]] = []
    for row in manifest["documents_manifest"]:
        relative = row["normalized_path"]
        path = selection_root / relative
        raw = path.read_bytes()
        if len(raw) != row["utf8_bytes"] or sha256_bytes(raw) != row["normalized_sha256"]:
            raise ValueError("selection file changed while building evaluation bundle")
        files.append((f"selection/{relative}", raw))
    with zipfile.ZipFile(output_bundle, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        info = zipfile.ZipInfo("selection_manifest.json", date_time=(1980, 1, 1, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        info.external_attr = 0o600 << 16
        archive.writestr(info, manifest_bytes)
        for name, raw in sorted(files):
            info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o600 << 16
            archive.writestr(info, raw)
    output_manifest.write_bytes(manifest_bytes)
    return sha256_file(output_manifest), sha256_file(output_bundle)


def load_panel(panel_root: Path, manifest_path: Path, manifest_sha256: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if manifest_path.is_symlink() or not manifest_path.is_file() or sha256_file(manifest_path) != manifest_sha256:
        raise ValueError("selection manifest is missing, linked, or has the wrong hash")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest.get("schema") != SCHEMA or manifest.get("label") != LABEL or
            manifest.get("data_role") != "selection" or
            manifest.get("selection_receipt_sha256") != SELECTION_RECEIPT_SHA256 or
            manifest.get("train_receipt_sha256") != TRAIN_RECEIPT_SHA256 or
            manifest.get("train_manifest_sha256") != TRAIN_MANIFEST_SHA256 or
            manifest.get("train_transplant_manifest_sha256") != TRAIN_TRANSPLANT_MANIFEST_SHA256 or
            manifest.get("target_tokenizer_sha256") != TOKENIZER_SHA256 or
            manifest.get("lockbox_access") != "none; no lockbox receipt, path, or content was opened"):
        raise ValueError("evaluation manifest has unexpected role, source pins, or lockbox declaration")
    split = manifest.get("split_check", {})
    if (split.get("left_role") != "train" or split.get("right_role") != "selection" or
            split.get("train_items") != 218_963 or split.get("selection_items") != EXPECTED_SELECTION_DOCUMENTS or
            split.get("item_key_overlap_count") != 0 or split.get("normalized_content_overlap_count") != 0):
        raise ValueError("evaluation manifest does not prove train/selection disjointness")
    if panel_root.is_symlink() or not panel_root.is_dir():
        raise ValueError("selection panel root must be an existing non-symlink directory")
    rows = manifest.get("documents_manifest")
    if not isinstance(rows, list) or len(rows) != EXPECTED_SELECTION_DOCUMENTS:
        raise ValueError("selection manifest has an unexpected document count")
    docs: list[dict[str, Any]] = []
    total = 0
    resolved_root = panel_root.resolve(strict=True)
    for row in rows:
        relative = row.get("normalized_path")
        if not isinstance(relative, str) or not NORMALIZED_RE.fullmatch(relative) or "lockbox" in relative.lower():
            raise ValueError("selection manifest has a non-normalized or unsafe path")
        path = panel_root / relative
        if path.is_symlink() or not path.is_file() or not path.resolve(strict=True).is_relative_to(resolved_root):
            raise ValueError("selection item is missing, linked, or escapes the selection root")
        raw = path.read_bytes()
        if len(raw) != row.get("utf8_bytes") or sha256_bytes(raw) != row.get("normalized_sha256"):
            raise ValueError("selection item differs from the pinned manifest")
        text = raw.decode("utf-8", errors="strict")
        if not text:
            raise ValueError("empty selection documents are not scored")
        docs.append({"item_key_sha256": row["item_key_sha256"], "text": text,
                     "bytes": len(raw)})
        total += len(raw)
    if total != EXPECTED_SELECTION_BYTES or total != manifest.get("unique_utf8_bytes"):
        raise ValueError("selection panel byte total differs from the manifest")
    return manifest, docs


def byte_windows(text: str, max_utf8_bytes: int) -> list[tuple[str, int]]:
    if max_utf8_bytes < 1:
        raise ValueError("window size must be positive")
    windows: list[tuple[str, int]] = []
    current: list[str] = []
    byte_count = 0
    for char in text:
        size = len(char.encode("utf-8"))
        if current and byte_count + size > max_utf8_bytes:
            windows.append(("".join(current), byte_count))
            current, byte_count = [], 0
        current.append(char)
        byte_count += size
    if current:
        windows.append(("".join(current), byte_count))
    if sum(size for _, size in windows) != len(text.encode("utf-8")):
        raise ValueError("byte windows do not tile the original UTF-8 document")
    return windows


def _summary(values: list[float]) -> dict[str, float | int]:
    if not values:
        raise ValueError("cannot summarize an empty score list")
    return {"count": len(values), "mean": statistics.fmean(values),
            "median": statistics.median(values)}


def score_model_pair(model: Any, tokenizer: Any, docs: list[dict[str, Any]],
                     overlay_weight: Any, window_bytes: int = 128,
                     batch_size: int = 16) -> dict[str, Any]:
    """Compare base and overlay distributions in one loaded, tied model on CPU or CUDA."""
    import torch

    if batch_size < 1:
        raise ValueError("batch size must be positive")
    input_weight = model.get_input_embeddings().weight
    output_weight = model.get_output_embeddings().weight
    tied = input_weight is output_weight or (
        input_weight.device == output_weight.device and input_weight.data_ptr() == output_weight.data_ptr())
    if not tied or input_weight.shape != overlay_weight.shape:
        raise ValueError("overlay scoring requires the exact tied embedding shape")
    if not getattr(model.config, "tie_word_embeddings", False):
        raise ValueError("overlay scoring requires a tied model configuration")
    bos_id = int(model.config.bos_token_id)
    eos_id = int(model.config.eos_token_id)
    pad_id = int(model.config.pad_token_id)
    vocab_size = int(model.config.vocab_size)
    if tuple(input_weight.shape) != (vocab_size, 2048) or vocab_size != 16_384:
        raise ValueError("scorer requires the pinned 16K LFM2.5 8B vocabulary table")
    if any(not 0 <= token_id < vocab_size for token_id in (bos_id, eos_id, pad_id)):
        raise ValueError("model special token id lies outside the 16K vocabulary")

    # Keep only normalized Stage A text in memory; no item text is written to output.
    sequences: list[dict[str, Any]] = []
    per_doc = [{"item_key_sha256": row["item_key_sha256"], "bytes": row["utf8_bytes"],
                "step0_nll_nats": 0.0, "healed_nll_nats": 0.0,
                "step0_eos_nll_nats": None, "healed_eos_nll_nats": None}
               for row in docs]
    for doc_index, row in enumerate(docs):
        windows = byte_windows(row["text"], window_bytes)
        for window_index, (window, span_bytes) in enumerate(windows):
            ids = list(tokenizer.encode(window, add_special_tokens=False).ids)
            if not ids or any(type(token_id) is not int or not 0 <= token_id < vocab_size for token_id in ids):
                raise ValueError("selection text has empty or out-of-range target tokenization")
            sequences.append({"ids": [bos_id, *ids], "doc_index": doc_index,
                              "span_bytes": span_bytes, "is_final_window": window_index + 1 == len(windows)})
    if sum(row["span_bytes"] for row in sequences) != sum(row["bytes"] for row in docs):
        raise ValueError("token windows do not cover the same source bytes as the panel")

    device = input_weight.device
    overlay = overlay_weight.to(device=device, dtype=input_weight.dtype)
    base_weight = input_weight.detach().clone()
    all_top32_base: list[float] = []
    all_top32_healed: list[float] = []
    all_top64_base: list[float] = []
    all_top64_healed: list[float] = []
    all_kl: list[float] = []
    total_target_positions = 0
    model.eval()
    model.config.use_cache = False
    for start in range(0, len(sequences), batch_size):
        batch = sequences[start:start + batch_size]
        lengths = [len(row["ids"]) for row in batch]
        width = max(lengths)
        ids = torch.full((len(batch), width), pad_id, dtype=torch.long, device=device)
        mask = torch.zeros_like(ids)
        for index, row in enumerate(batch):
            n = lengths[index]
            ids[index, :n] = torch.tensor(row["ids"], dtype=torch.long, device=device)
            mask[index, :n] = 1
        valid_width = max(width - 1, 1)
        position_mask = torch.arange(valid_width, device=device)[None, :] < (
            torch.tensor(lengths, device=device)[:, None] - 1)
        with torch.inference_mode():
            base_logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
            base_logp = torch.log_softmax(base_logits.float(), dim=-1)
            del base_logits
            with torch.no_grad():
                input_weight.copy_(overlay)
            try:
                healed_logits = model(input_ids=ids, attention_mask=mask, use_cache=False).logits
                healed_logp = torch.log_softmax(healed_logits.float(), dim=-1)
                del healed_logits
                # Content predictions use input positions before the final token;
                # the final position is reserved for the separate EOS score.
                base_content = base_logp[:, :valid_width, :]
                healed_content = healed_logp[:, :valid_width, :]
                target_ids = ids[:, 1:]
                valid = position_mask[:, :target_ids.shape[1]]
                base_nll = -base_content.gather(2, target_ids[..., None]).squeeze(-1)
                healed_nll = -healed_content.gather(2, target_ids[..., None]).squeeze(-1)
                kl = (base_content.exp() * (base_content - healed_content)).sum(-1)
                k = min(64, vocab_size)
                base_top = torch.topk(base_content, k, dim=-1).values.exp()
                healed_top = torch.topk(healed_content, k, dim=-1).values.exp()
                for values, destination in (
                    (base_top[..., :32].sum(-1), all_top32_base),
                    (healed_top[..., :32].sum(-1), all_top32_healed),
                    (base_top.sum(-1), all_top64_base),
                    (healed_top.sum(-1), all_top64_healed),
                    (kl, all_kl),
                ):
                    destination.extend(values.masked_select(valid).detach().float().cpu().tolist())
                for row_index, row in enumerate(batch):
                    n_targets = lengths[row_index] - 1
                    selected_base = base_nll[row_index, :n_targets]
                    selected_healed = healed_nll[row_index, :n_targets]
                    per = per_doc[row["doc_index"]]
                    per["step0_nll_nats"] += float(selected_base.sum().item())
                    per["healed_nll_nats"] += float(selected_healed.sum().item())
                    if row["is_final_window"]:
                        per["step0_eos_nll_nats"] = float(-base_logp[row_index, lengths[row_index] - 1, eos_id].item())
                        per["healed_eos_nll_nats"] = float(-healed_logp[row_index, lengths[row_index] - 1, eos_id].item())
                total_target_positions += int(valid.sum().item())
            finally:
                with torch.no_grad():
                    input_weight.copy_(base_weight)
    if any(row["step0_eos_nll_nats"] is None or row["healed_eos_nll_nats"] is None for row in per_doc):
        raise ValueError("one or more Stage A documents did not receive an EOS score")
    total_bytes = sum(row["bytes"] for row in docs)
    base_total = sum(row["step0_nll_nats"] for row in per_doc)
    healed_total = sum(row["healed_nll_nats"] for row in per_doc)
    return {
        "scored_tokens": total_target_positions,
        "bytes_scored": total_bytes,
        "step0": {"bits_per_byte": base_total / LN2 / total_bytes,
                  "total_nll_nats": base_total,
                  "eos_nll_nats_per_document": _summary([row["step0_eos_nll_nats"] for row in per_doc]),
                  "top32_mass": _summary(all_top32_base), "top64_mass": _summary(all_top64_base)},
        "healed": {"bits_per_byte": healed_total / LN2 / total_bytes,
                   "total_nll_nats": healed_total,
                   "eos_nll_nats_per_document": _summary([row["healed_eos_nll_nats"] for row in per_doc]),
                   "top32_mass": _summary(all_top32_healed), "top64_mass": _summary(all_top64_healed)},
        "soft_target_kl_step0_to_healed_nats_per_position": _summary(all_kl),
        "per_document": [{"item_key_sha256": row["item_key_sha256"], "bytes": row["bytes"],
                          "step0_bits_per_byte": row["step0_nll_nats"] / LN2 / row["bytes"],
                          "healed_bits_per_byte": row["healed_nll_nats"] / LN2 / row["bytes"],
                          "step0_eos_nll_nats": row["step0_eos_nll_nats"],
                          "healed_eos_nll_nats": row["healed_eos_nll_nats"]}
                         for row in per_doc],
    }


def score_panel(args: argparse.Namespace) -> dict[str, Any]:
    gate = heal.verify_cuda_gate(args.admitted_receipt, args.admitted_receipt_sha256, "cuda:0")
    if (args.panel_manifest.is_symlink() or not args.panel_manifest.is_file() or
            sha256_file(args.panel_manifest) != args.panel_manifest_sha256):
        raise ValueError("selection panel manifest SHA-256 mismatch")
    manifest, docs = load_panel(args.panel_root, args.panel_manifest, args.panel_manifest_sha256)
    initial = trainer.validate_initial_checkpoint(args.model_dir)
    if initial["manifest_sha256"] != TRAIN_TRANSPLANT_MANIFEST_SHA256:
        raise ValueError("step-zero model is not the pinned 8B LFM transplant")
    if (args.healing_manifest.is_symlink() or not args.healing_manifest.is_file() or
            sha256_file(args.healing_manifest) != HEALING_MANIFEST_SHA256):
        raise ValueError("healing manifest SHA-256 mismatch")
    healing = json.loads(args.healing_manifest.read_text(encoding="utf-8"))
    if (healing.get("base_transplant_manifest_sha256") != initial["manifest_sha256"] or
            healing.get("target_tokenizer_sha256") != TOKENIZER_SHA256 or
            healing.get("train_manifest_sha256") != TRAIN_MANIFEST_SHA256 or
            healing.get("train_role") != "train" or healing.get("label") != LABEL or
            healing.get("training_steps") != 100):
        raise ValueError("healing overlay is not the pinned 100-step train-role candidate")
    if (args.overlay.is_symlink() or not args.overlay.is_file() or
            sha256_file(args.overlay) != HEALING_OVERLAY_SHA256 or
            sha256_file(args.overlay) != healing.get("overlay_file_sha256")):
        raise ValueError("healing overlay SHA-256 mismatch")
    gate = heal.verify_cuda_gate(args.admitted_receipt, args.admitted_receipt_sha256, "cuda:0")
    import torch
    from safetensors.torch import load_file
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM

    if torch.cuda.device_count() != 1:
        raise ValueError("launch must expose exactly one admitted physical GPU")
    if args.tokenizer_json.is_symlink() or not args.tokenizer_json.is_file():
        raise ValueError("target tokenizer must be a regular file")
    tokenizer = Tokenizer.from_file(str(args.tokenizer_json))
    if sha256_file(args.tokenizer_json) != TOKENIZER_SHA256 or tokenizer.get_vocab_size(with_added_tokens=True) != 16_384:
        raise ValueError("target tokenizer hash/effective size mismatch")
    config_path = args.model_dir / "config.json"
    if config_path.is_symlink() or not config_path.is_file():
        raise ValueError("resized model config must be a regular file")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if (config.get("bos_token_id"), config.get("eos_token_id"), config.get("pad_token_id")) != (16_373, 16_378, 1):
        raise ValueError("resized model special-token IDs differ from the pinned LFM mapping")
    gate = heal.verify_cuda_gate(args.admitted_receipt, args.admitted_receipt_sha256, "cuda:0")
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(
        str(args.model_dir), local_files_only=True, torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True, device_map="cuda:0")
    if model.__class__.__name__ != "Lfm2MoeForCausalLM":
        raise ValueError(f"unexpected model architecture {model.__class__.__name__}")
    overlay_tensors = load_file(str(args.overlay), device="cpu")
    if set(overlay_tensors) != {"tied_vocab_embedding.weight"}:
        raise ValueError("overlay has unexpected tensor keys")
    gate = heal.verify_cuda_gate(args.admitted_receipt, args.admitted_receipt_sha256, "cuda:0")
    score = score_model_pair(model, tokenizer, docs, overlay_tensors["tied_vocab_embedding.weight"],
                             args.window_bytes, args.batch_size)
    torch.cuda.synchronize()
    score.update({
        "schema": "tensor64-lfm25-vocab16k-stagea-paired-score-v1", "label": LABEL,
        "evidence": "HOST / UNCLEAN", "evaluation_role": manifest["data_role"],
        "selection_panel_manifest_sha256": args.panel_manifest_sha256,
        "selection_receipt_sha256": manifest["selection_receipt_sha256"],
        "train_receipt_sha256": manifest["train_receipt_sha256"],
        "train_manifest_sha256": manifest["train_manifest_sha256"],
        "train_selection_split_check": manifest["split_check"],
        "base_transplant_manifest_sha256": initial["manifest_sha256"],
        "healing_manifest_sha256": HEALING_MANIFEST_SHA256,
        "overlay_sha256": HEALING_OVERLAY_SHA256,
        "target_tokenizer_sha256": TOKENIZER_SHA256,
        "model_revision": heal.SOURCE_REVISION,
        "bos_token_id": int(model.config.bos_token_id), "eos_token_id": int(model.config.eos_token_id),
        "pad_token_id": int(model.config.pad_token_id), "window_utf8_bytes": args.window_bytes,
        "batch_size": args.batch_size, "dtype": "bfloat16", "elapsed_seconds": time.perf_counter() - started,
        "cuda_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
        "cuda_peak_reserved_bytes": int(torch.cuda.max_memory_reserved()),
        "admitted_launch": gate, "residuals": heal.RESIDUALS,
        "lockbox_access": "none; scorer accepts only the selection role and never opens the lockbox receipt or paths",
    })
    return score


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="mode", required=True)
    pack = sub.add_parser("pack-selection")
    pack.add_argument("--selection-root", type=Path, required=True)
    pack.add_argument("--selection-receipt", type=Path, required=True)
    pack.add_argument("--train-receipt", type=Path, required=True)
    pack.add_argument("--train-manifest", type=Path, required=True)
    pack.add_argument("--output-manifest", type=Path, required=True)
    pack.add_argument("--output-bundle", type=Path, required=True)
    score = sub.add_parser("score-pair")
    score.add_argument("--model-dir", type=Path, required=True)
    score.add_argument("--overlay", type=Path, required=True)
    score.add_argument("--healing-manifest", type=Path, required=True)
    score.add_argument("--tokenizer-json", type=Path, required=True)
    score.add_argument("--panel-root", type=Path, required=True)
    score.add_argument("--panel-manifest", type=Path, required=True)
    score.add_argument("--panel-manifest-sha256", required=True)
    score.add_argument("--window-bytes", type=int, default=128)
    score.add_argument("--batch-size", type=int, default=16)
    score.add_argument("--admitted-receipt", type=Path)
    score.add_argument("--admitted-receipt-sha256")
    score.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.mode == "pack-selection":
            manifest = build_panel_manifest(args.selection_root, args.selection_receipt,
                                            args.train_receipt, args.train_manifest)
            manifest_sha, bundle_sha = write_panel_bundle(manifest, args.selection_root,
                                                          args.output_manifest, args.output_bundle)
            print(json.dumps({"label": LABEL, "role": "selection", "documents": manifest["documents"],
                              "utf8_bytes": manifest["unique_utf8_bytes"],
                              "manifest_sha256": manifest_sha, "bundle_sha256": bundle_sha}, sort_keys=True))
        else:
            if (args.output.exists() or args.output.is_symlink() or
                    not args.output.parent.is_dir() or args.output.parent.is_symlink()):
                raise FileExistsError("score output must have an existing parent and a create-only path")
            if args.window_bytes < 1 or args.batch_size < 1:
                raise ValueError("window size and batch size must be positive")
            result = score_panel(args)
            raw = (json.dumps(result, sort_keys=True, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
            args.output.write_bytes(raw)
            print(json.dumps({"label": LABEL, "evaluation_role": "selection",
                              "bytes_scored": result["bytes_scored"],
                              "step0_bpb": result["step0"]["bits_per_byte"],
                              "healed_bpb": result["healed"]["bits_per_byte"],
                              "kl_nats_per_position": result["soft_target_kl_step0_to_healed_nats_per_position"],
                              "output_sha256": sha256_file(args.output)}, sort_keys=True), flush=True)
        return 0
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
