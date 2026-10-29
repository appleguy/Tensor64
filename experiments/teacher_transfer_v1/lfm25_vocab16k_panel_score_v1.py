#!/usr/bin/env python3
"""Re-score the final special-preserving LFM 16K tokenizer on pinned roles.

The train panel is the predeclared first 4,096 train receipt items (same 16.344
MB panel used by the earlier tokenizer comparison). Selection and confirmation
are measured for reporting only and are never written as training data. This
script reads only normalized items in train, selection, and confirmation; it
never opens the lockbox role or writes source text.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from experiments.teacher_transfer_v1.lfm25_vocab16k_split_disjointness_v1 import (
    EXPECTED_COUNTS, ROLE_RECEIPT_SHA256,
)
from experiments.teacher_transfer_v1.lfm25_vocab16k_builder_v1 import (
    ByteLevelBPE, UNICODE_TO_BYTE, effective_vocab,
)


SOURCE_TOKENIZER_SHA256 = "c4687c0046da6579aba6f9aa713e9bed61e5fd210b0e012028ae57751d028689"
TARGET_TOKENIZER_SHA256 = "893dc5871adad81eb4b9526b652e7b4b24043a2e95a47e72cfdbddafee0cf356"
LIGHTNING_TOKENIZER_SHA256 = "b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98"
TRAIN_PANEL_DOCUMENTS = 4_096
TRAIN_PANEL_BYTES = 16_344_028
CORE_SPECIALS = ("<|pad|>", "<|startoftext|>", "<|endoftext|>", "<|im_start|>", "<|im_end|>")
RESIDUALS = [
    "178 train-role and 4 validation-role historical HMAC hits remain unmapped.",
    "297 train-role and 2 selection-role lexical candidates remain excluded by the current sidecar.",
    "No complete semantic, source-family, or all-turn SFT contamination audit is claimed.",
    "Stage A (selection) and Stage B (confirmation) are reporting-only and never training inputs.",
    "The lockbox role was not opened, read, used, or scored.",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_encoder(path: Path, expected_sha: str) -> tuple[ByteLevelBPE, dict[str, int], dict[int, str]]:
    actual = sha256_file(path)
    if actual != expected_sha:
        raise ValueError(f"tokenizer SHA mismatch for {path.name}: {actual}")
    data = json.loads(path.read_text(encoding="utf-8"))
    encoder = ByteLevelBPE(data)
    by_text, by_id = effective_vocab(data)
    if len(by_id) != 16_384 and path.name != "lfm25_8b_base_tokenizer.json":
        raise ValueError(f"16K tokenizer effective size mismatch: {path.name}")
    return encoder, by_text, by_id


def _token_bytes(encoder: ByteLevelBPE, token_id: int) -> bytes:
    added = encoder.added_by_id.get(token_id)
    if added is not None:
        return added["content"].encode("utf-8", "strict")
    token = encoder.id_to_text[token_id]
    return bytes(UNICODE_TO_BYTE[ch] for ch in token)


def _boundaries(encoder: ByteLevelBPE, ids: list[int]) -> set[int]:
    offset = 0
    result: set[int] = set()
    for token_id in ids:
        offset += len(_token_bytes(encoder, token_id))
        result.add(offset)
    return result


def _empty_metrics() -> dict[str, Any]:
    return {"documents": 0, "utf8_bytes": 0, "tokens": 0,
            "shared_boundary_count": 0, "target_boundary_count": 0,
            "roundtrip_documents": 0, "special_token_counts": {}}


def _digit_metrics(encoder: ByteLevelBPE, docs: list[str]) -> dict[str, Any]:
    groups = {"1": {"groups": 0, "tokens": 0, "single_token_groups": 0},
              "2": {"groups": 0, "tokens": 0, "single_token_groups": 0},
              "3": {"groups": 0, "tokens": 0, "single_token_groups": 0}}
    for text in docs:
        for match in re.finditer(r"\d+", text):
            run = match.group(0)
            for start in range(0, len(run), 3):
                chunk = run[start:start + 3]
                bucket = groups[str(len(chunk))]
                token_count = len(encoder.encode(chunk))
                bucket["groups"] += 1
                bucket["tokens"] += token_count
                bucket["single_token_groups"] += int(token_count == 1)
    return groups


def _special_report(teacher: ByteLevelBPE, candidate: ByteLevelBPE,
                    teacher_vocab: dict[str, int], candidate_vocab: dict[str, int]) -> dict[str, Any]:
    source_added = {text: meta["id"] for text, meta in teacher.added_by_text.items()}
    target_added = {text: meta["id"] for text, meta in candidate.added_by_text.items()}
    if source_added.keys() != target_added.keys():
        raise ValueError("candidate did not preserve the exact source AddedToken set")
    return {
        "source_added_token_count": len(source_added),
        "target_added_token_count": len(target_added),
        "preserved_added_token_count": len(source_added.keys() & target_added.keys()),
        "target_special_ids": {name: candidate_vocab.get(name) for name in CORE_SPECIALS},
        "source_special_ids": {name: teacher_vocab.get(name) for name in CORE_SPECIALS},
        "unknown_token": candidate.model.get("unk_token"),
    }


def score(root: Path, source_path: Path, target_path: Path, lightning_path: Path,
          created_utc: str | None = None) -> dict[str, Any]:
    source, source_vocab, _ = load_encoder(source_path, SOURCE_TOKENIZER_SHA256)
    target, target_vocab, target_by_id = load_encoder(target_path, TARGET_TOKENIZER_SHA256)
    lightning, lightning_vocab, lightning_by_id = load_encoder(lightning_path, LIGHTNING_TOKENIZER_SHA256)
    roles = ["train", "selection", "confirmation"]
    role_texts: dict[str, list[str]] = {}
    role_item_digest: dict[str, str] = {}
    for role in roles:
        receipt_path = root / f"{role}.receipt.json"
        if sha256_file(receipt_path) != ROLE_RECEIPT_SHA256[role]:
            raise ValueError(f"role receipt hash changed: {role}")
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        items = receipt.get("items", [])
        if len(items) != EXPECTED_COUNTS[role] or receipt.get("role") != role:
            raise ValueError(f"unexpected role receipt contents: {role}")
        selected_items = items[:TRAIN_PANEL_DOCUMENTS] if role == "train" else items
        texts = []
        key_hash = hashlib.sha256()
        byte_total = 0
        for i, item in enumerate(selected_items):
            # Read normalized train/Stage A/Stage B text only. No lockbox path
            # is constructed or read by this code.
            rel = Path(item["normalized_path"])
            if rel.is_absolute() or ".." in rel.parts or "lockbox" in rel.parts:
                raise ValueError(f"unsafe role-relative normalized path in {role}")
            raw = (root / role / rel).read_bytes()
            if hashlib.sha256(raw).hexdigest() != item["normalized_sha256"]:
                raise ValueError(f"normalized item hash mismatch: {role} row {i}")
            text = raw.decode("utf-8", "strict")
            if text.encode("utf-8", "strict") != raw:
                raise ValueError(f"UTF-8 round-trip mismatch: {role} row {i}")
            texts.append(text)
            byte_total += len(raw)
            key_hash.update(item["item_key_sha256"].encode("ascii") + b"\n")
        if role == "train" and (len(texts) != TRAIN_PANEL_DOCUMENTS or byte_total != TRAIN_PANEL_BYTES):
            raise ValueError("the pinned predeclared train panel changed")
        role_texts[role] = texts
        role_item_digest[role] = key_hash.hexdigest()

    metrics: dict[str, Any] = {}
    all_docs: list[str] = []
    for role, docs in role_texts.items():
        all_docs.extend(docs)
        ref = _empty_metrics()
        candidates = {"lfm_global_mass16k": _empty_metrics(), "lightning16k": _empty_metrics()}
        for text in docs:
            teacher_ids = source.encode(text)
            if source.decode(teacher_ids, skip_special_tokens=False) != text:
                raise ValueError(f"source UTF-8/tokenizer round-trip mismatch in {role}")
            teacher_boundaries = _boundaries(source, teacher_ids)
            ref["documents"] += 1
            ref["utf8_bytes"] += len(text.encode("utf-8"))
            ref["tokens"] += len(teacher_ids)
            for name, encoder in (("lfm_global_mass16k", target), ("lightning16k", lightning)):
                ids = encoder.encode(text)
                if encoder.decode(ids, skip_special_tokens=False) != text:
                    raise ValueError(f"{name} UTF-8/tokenizer round-trip mismatch in {role}")
                boundaries = _boundaries(encoder, ids)
                row = candidates[name]
                row["documents"] += 1
                row["utf8_bytes"] += len(text.encode("utf-8"))
                row["tokens"] += len(ids)
                row["shared_boundary_count"] += len(teacher_boundaries & boundaries)
                row["target_boundary_count"] += len(boundaries)
                row["roundtrip_documents"] += 1
                for token_id in ids:
                    item = encoder.added_by_id.get(token_id)
                    if item is not None:
                        token = item["content"]
                        row["special_token_counts"][token] = row["special_token_counts"].get(token, 0) + 1
        role_metrics = {}
        for name, row in candidates.items():
            row["bytes_per_token"] = row["utf8_bytes"] / row["tokens"] if row["tokens"] else None
            row["pooled_shared_boundary_eligibility"] = (
                row["shared_boundary_count"] / row["target_boundary_count"]
                if row["target_boundary_count"] else None)
            row["digit_groups"] = _digit_metrics(target if name == "lfm_global_mass16k" else lightning, docs)
            role_metrics[name] = row
        role_metrics["lfm_source_125k"] = {
            "documents": ref["documents"], "utf8_bytes": ref["utf8_bytes"],
            "tokens": ref["tokens"],
            "bytes_per_token": ref["utf8_bytes"] / ref["tokens"] if ref["tokens"] else None,
            "roundtrip_documents": ref["documents"],
        }
        metrics[role] = role_metrics

    target_exact = sum(1 for token in target_vocab if token in source_vocab)
    lightning_exact = sum(1 for token in lightning_vocab if token in source_vocab)
    if target_exact != len(target_by_id):
        raise ValueError("final LFM candidate has target strings without exact source byte rows")
    special_report = _special_report(source, target, source_vocab, target_vocab)
    synthetic_digits = {}
    for name, encoder in (("lfm_global_mass16k", target), ("lightning16k", lightning)):
        digit_cases = {}
        for text in ("1", "12", "123", "1234", "123456789"):
            ids = encoder.encode(text)
            if encoder.decode(ids, skip_special_tokens=False) != text:
                raise ValueError(f"digit fixture round-trip failed for {name}/{text}")
            digit_cases[str(len(text))] = {"tokens": len(ids), "ids": ids}
        synthetic_digits[name] = digit_cases
    return {
        "schema": "tensor64-lfm25-vocab16k-panel-score-v1",
        "label": "UNCLEAN",
        "created_utc": created_utc or datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "method": "HOST CPU reference ByteLevelBPE; pooled shared-boundary eligibility is sum(per-document shared UTF-8 byte-end offsets) / sum(target token end offsets).",
        "inputs": {
            "source_lfm_tokenizer_sha256": SOURCE_TOKENIZER_SHA256,
            "final_lfm_16k_tokenizer_sha256": TARGET_TOKENIZER_SHA256,
            "lightning16k_tokenizer_sha256": LIGHTNING_TOKENIZER_SHA256,
            "role_receipt_sha256": ROLE_RECEIPT_SHA256,
            "train_panel": {"selection": "first 4,096 normalized items in the pinned train receipt, fixed before this score", "documents": TRAIN_PANEL_DOCUMENTS, "utf8_bytes": TRAIN_PANEL_BYTES, "item_key_sequence_sha256": role_item_digest["train"]},
            "selection_item_key_sequence_sha256": role_item_digest["selection"],
            "confirmation_item_key_sequence_sha256": role_item_digest["confirmation"],
        },
        "roles": metrics,
        "exact_string_map": {
            "lfm_global_mass16k": {"target_rows": len(target_by_id), "exact_source_token_strings": target_exact,
                                    "unmatched": len(target_by_id) - target_exact},
            "lightning16k": {"target_rows": len(lightning_by_id), "exact_source_token_strings": lightning_exact,
                             "unmatched": len(lightning_by_id) - lightning_exact},
        },
        "specials": special_report,
        "digit_fixtures": synthetic_digits,
        "unknown_token": {"lfm_global_mass16k": target.model.get("unk_token"),
                          "lightning16k": lightning.model.get("unk_token")},
        "residuals": RESIDUALS,
        "limits": ["No model weights were loaded or scored.",
                   "Selection and confirmation are report-only and must not enter any training dataset.",
                   "Boundary eligibility is a tokenizer alignment statistic, not a softmax-mass or quality measurement."],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role-root", type=Path, required=True)
    parser.add_argument("--source-tokenizer", type=Path, required=True)
    parser.add_argument("--target-tokenizer", type=Path, required=True)
    parser.add_argument("--lightning-tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error("output is create-only and already exists")
    if not args.output.parent.is_dir() or args.output.parent.is_symlink():
        parser.error("output parent must already exist and may not be a symlink")
    start = time.monotonic()
    report = score(args.role_root, args.source_tokenizer, args.target_tokenizer,
                   args.lightning_tokenizer)
    report["elapsed_seconds"] = time.monotonic() - start
    args.output.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"label": report["label"], "train": report["roles"]["train"],
                      "selection": report["roles"]["selection"],
                      "confirmation": report["roles"]["confirmation"],
                      "output_sha256": sha256_file(args.output),
                      "elapsed_seconds": report["elapsed_seconds"]}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
