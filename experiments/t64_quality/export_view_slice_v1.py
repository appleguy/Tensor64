#!/usr/bin/env python3
"""Export a bounded, token-only train/validation slice from a G1-style root.

The input root is immutable. The train candidate set is the supplied sorted
document view; validation candidates come from documents whose holdout bit 0 is
set. Both exports exclude locked-eval (bit 1) and persona (bit 2 / value 4)
documents, select whole EOS-terminated documents, and contain no source text or
per-document metadata.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

try:
    from experiments.t64_quality.document_corpus_view_v1 import (
        METADATA_DTYPE,
        _hash_priorities,
    )
except ModuleNotFoundError:  # direct script invocation from this directory
    from document_corpus_view_v1 import METADATA_DTYPE, _hash_priorities


ROOT_SCHEMA = "t64-document-superset-root-v1"
VIEW_RECEIPT_SCHEMA = "t64-document-view-receipt-v1"
EXPORT_SCHEMA = "t64-public-token-slice-export-v1"
CHUNK_ROWS = 262_144
DEFAULT_READ_CHUNK_BYTES = 64 << 20
TRAIN_SHARD_TOKENS = 25_000_000
PREFIX_650M_SHARDS = 26
PREFIX_650M_TOKENS = TRAIN_SHARD_TOKENS * PREFIX_650M_SHARDS
LOCKED_EVAL_BIT = 0b010
VAL_BIT = 0b001
PERSONA_BIT = 0b100


def _sha256(path: Path, block_bytes: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(block_bytes), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_json(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"),
                        ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def _pretty_json(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2,
                       ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def _read_json(path: Path) -> tuple[dict[str, Any], bytes]:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"missing or symlinked JSON file: {path.name}")
    raw = path.read_bytes()
    try:
        value = json.loads(raw)
    except Exception as exc:
        raise ValueError(f"invalid JSON file: {path.name}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"JSON root must be an object: {path.name}")
    return value, raw


def _safe_child(parent: Path, relative: str, label: str) -> Path:
    if not isinstance(relative, str) or not relative:
        raise ValueError(f"{label} must be a nonempty relative path")
    rel = Path(relative)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"{label} must stay inside its parent directory")
    path = parent / rel
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"{label} is missing or invalid")
    return path


def _manifest_sha(files: dict[str, Any], name: str) -> str | None:
    entry = files.get(name)
    if isinstance(entry, str):
        return entry
    if isinstance(entry, dict):
        return entry.get("sha256")
    return None


def _verify_registered_file(root: Path, files: dict[str, Any], relative: str) -> Path:
    path = _safe_child(root, relative, f"root file {relative}")
    expected = _manifest_sha(files, relative)
    if not isinstance(expected, str) or len(expected) != 64:
        raise ValueError(f"root manifest has no SHA-256 for {relative}")
    try:
        bytes.fromhex(expected)
    except ValueError as exc:
        raise ValueError(f"root manifest has an invalid SHA-256 for {relative}") from exc
    if _sha256(path) != expected:
        raise ValueError(f"root file SHA-256 mismatch: {relative}")
    entry = files.get(relative)
    if isinstance(entry, dict) and entry.get("bytes") != path.stat().st_size:
        raise ValueError(f"root file byte count mismatch: {relative}")
    return path


def _registries(manifest: dict[str, Any]) -> tuple[dict[int, dict[str, Any]],
                                                     dict[int, dict[str, Any]],
                                                     set[int]]:
    registries = manifest.get("registries")
    if not isinstance(registries, dict):
        raise ValueError("root manifest is missing registries")
    for key in ("sources", "shards", "policy_screens", "source_groups"):
        if key not in registries:
            raise ValueError(f"root manifest registry missing: {key}")

    sources: dict[int, dict[str, Any]] = {}
    raw_sources = registries["sources"]
    if not isinstance(raw_sources, list):
        raise ValueError("source registry must be a list")
    for row in raw_sources:
        if not isinstance(row, dict):
            raise ValueError("invalid source registry row")
        source_id = row.get("source_id")
        if isinstance(source_id, bool) or not isinstance(source_id, int) or source_id < 0:
            raise ValueError("invalid source_id")
        if source_id in sources:
            raise ValueError("duplicate source_id")
        if not isinstance(row.get("name"), str) or not row["name"]:
            raise ValueError("source registry row needs a name")
        if not isinstance(row.get("license"), str) or not isinstance(row.get("revision"), str):
            raise ValueError("source registry row needs license and revision")
        sources[source_id] = row

    shards: dict[int, dict[str, Any]] = {}
    raw_shards = registries["shards"]
    if not isinstance(raw_shards, list):
        raise ValueError("shard registry must be a list")
    for row in raw_shards:
        if not isinstance(row, dict):
            raise ValueError("invalid shard registry row")
        shard_id = row.get("shard_id")
        source_id = row.get("source_id")
        if (isinstance(shard_id, bool) or not isinstance(shard_id, int) or shard_id < 0 or
                shard_id in shards):
            raise ValueError("invalid or duplicate shard_id")
        if isinstance(source_id, bool) or not isinstance(source_id, int) or source_id not in sources:
            raise ValueError("shard registry references an unknown source")
        digest = row.get("lfs_sha256")
        if (not isinstance(row.get("filename"), str) or not isinstance(digest, str) or
                len(digest) != 64):
            raise ValueError("shard registry row needs filename and LFS SHA-256")
        try:
            bytes.fromhex(digest)
        except ValueError as exc:
            raise ValueError("shard registry has an invalid LFS SHA-256") from exc
        shards[shard_id] = row

    raw_policies = registries["policy_screens"]
    if not isinstance(raw_policies, list):
        raise ValueError("policy-screen registry must be a list")
    policies: set[int] = set()
    for row in raw_policies:
        if not isinstance(row, dict):
            raise ValueError("invalid policy-screen registry row")
        version = row.get("policy_screen_version")
        if isinstance(version, bool) or not isinstance(version, int) or version in policies:
            raise ValueError("invalid or duplicate policy-screen version")
        policies.add(version)
    if not sources or not shards or not policies:
        raise ValueError("root registries must contain sources, shards and policy screens")
    return sources, shards, policies


def _load_root(root: Path, tokenizer_arg: Path) -> dict[str, Any]:
    if root.is_symlink() or not root.is_dir():
        raise ValueError("invalid corpus root")
    manifest_path = root / "build_manifest.json"
    manifest, manifest_bytes = _read_json(manifest_path)
    if manifest.get("schema") != ROOT_SCHEMA or manifest.get("pretrain_only") is not True:
        raise ValueError("export requires a pretrain_only t64-document-superset-root-v1 root")
    if manifest.get("document_index", {}).get("schema") != "t64-document-binary-index-v1":
        raise ValueError("root document-index schema is unsupported")
    token_count = manifest.get("tokens")
    doc_count = manifest.get("docs")
    if (isinstance(token_count, bool) or not isinstance(token_count, int) or token_count <= 0 or
            isinstance(doc_count, bool) or not isinstance(doc_count, int) or doc_count <= 0):
        raise ValueError("root manifest needs positive document and token counts")

    tokenizer_info = manifest.get("tokenizer")
    if (not isinstance(tokenizer_info, dict) or tokenizer_info.get("vocab_size") != 8192 or
            tokenizer_info.get("dtype") != "uint16"):
        raise ValueError("root must declare the frozen 8192-token uint16 tokenizer")
    expected_tokenizer_sha = tokenizer_info.get("sha256")
    tokenizer_path = tokenizer_arg / "tokenizer.json" if tokenizer_arg.is_dir() else tokenizer_arg
    if tokenizer_path.is_symlink() or not tokenizer_path.is_file():
        raise ValueError("tokenizer.json is missing or symlinked")
    if _sha256(tokenizer_path) != expected_tokenizer_sha:
        raise ValueError("tokenizer SHA-256 does not match the root manifest")

    files = manifest.get("files")
    if not isinstance(files, dict):
        raise ValueError("root manifest files must map relative paths to hashes")
    sources, shards, policies = _registries(manifest)
    group = manifest["registries"]["source_groups"]
    if not isinstance(group, dict) or not isinstance(group.get("path"), str):
        raise ValueError("source-group registry is invalid")
    if not isinstance(group.get("sha256"), str) or len(group["sha256"]) != 64:
        raise ValueError("source-group registry needs a SHA-256")
    try:
        bytes.fromhex(group["sha256"])
    except ValueError as exc:
        raise ValueError("source-group registry has an invalid SHA-256") from exc

    names = {
        "tokens": "general.bin",
        "start": "general.doc_spans.start.npy",
        "length": "general.doc_spans.length.npy",
        "cumulative": "general.doc_spans.cumulative_starts.npy",
        "metadata": "general.doc_spans.metadata.npy",
    }
    paths: dict[str, Path] = {"manifest": manifest_path, "tokenizer": tokenizer_path}
    for key in ("start", "length", "cumulative", "metadata"):
        paths[key] = _verify_registered_file(root, files, names[key])
    paths["tokens"] = _safe_child(root, names["tokens"], "root general.bin")
    if paths["tokens"].stat().st_size != token_count * np.dtype("<u2").itemsize:
        raise ValueError("general.bin byte count disagrees with root token count")
    arrays = {}
    for key in ("start", "length", "cumulative", "metadata"):
        try:
            arrays[key] = np.load(paths[key], mmap_mode="r", allow_pickle=False)
        except Exception as exc:
            raise ValueError(f"invalid root index array: {names[key]}") from exc
    if any(array.shape != (doc_count,) for array in arrays.values()):
        raise ValueError("root index arrays must contain one row per document")
    if arrays["start"].dtype != np.dtype("<i8") or arrays["length"].dtype != np.dtype("<i8"):
        raise ValueError("root span arrays must use little-endian int64")
    if arrays["cumulative"].dtype != np.dtype("<i8"):
        raise ValueError("root cumulative starts must use little-endian int64")
    if arrays["metadata"].dtype != METADATA_DTYPE:
        raise ValueError("root metadata dtype does not match the frozen schema")

    locked = manifest.get("locked_eval")
    if not isinstance(locked, dict) or locked.get("schema") != "t64-locked-eval-scan-v1":
        raise ValueError("root has no locked-eval scan contract")
    hits_path = _safe_child(root, locked.get("hits_file", ""), "locked-eval hit sidecar")
    expected_hits_sha = _manifest_sha(files, locked["hits_file"])
    if not isinstance(expected_hits_sha, str) or _sha256(hits_path) != expected_hits_sha:
        raise ValueError("locked-eval sidecar SHA-256 disagrees with root manifest")
    hits, _ = _read_json(hits_path)
    hit_ordinals = hits.get("doc_ordinals")
    hit_shas = hits.get("doc_sha256")
    if (not isinstance(hit_ordinals, list) or not isinstance(hit_shas, list) or
            any(isinstance(x, bool) or not isinstance(x, int) for x in hit_ordinals) or
            hit_ordinals != sorted(set(hit_ordinals)) or
            any(x < 0 or x >= doc_count for x in hit_ordinals)):
        raise ValueError("locked-eval hit ordinals must be sorted unique valid document ordinals")
    if (not isinstance(locked.get("total_hit_count"), int) or
            locked["total_hit_count"] != len(hit_ordinals) or
            len(hit_ordinals) != len(hit_shas)):
        raise ValueError("locked-eval sidecar counts disagree with the root manifest")
    if hit_shas != sorted(set(hit_shas)) or any(not isinstance(x, str) or len(x) != 64 for x in hit_shas):
        raise ValueError("locked-eval document SHA list is invalid")
    exclusion_sha = hashlib.sha256("\n".join(hit_shas).encode("utf-8")).hexdigest()
    if exclusion_sha != locked.get("exclusion_set_sha256"):
        raise ValueError("locked-eval exclusion SHA disagrees with the root manifest")
    split_counts = locked.get("split_hit_counts")
    if (not isinstance(split_counts, dict) or set(split_counts) != {"train", "val"} or
            any(isinstance(split_counts[name], bool) or not isinstance(split_counts[name], int) or
                split_counts[name] < 0 for name in ("train", "val")) or
            sum(split_counts.values()) != len(hit_ordinals)):
        raise ValueError("locked-eval split counts are invalid")

    group_path = _verify_registered_file(root, files, group["path"])
    if _sha256(group_path) != group["sha256"]:
        raise ValueError("source-group registry SHA-256 mismatch")

    return {
        "path": root,
        "manifest": manifest,
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "files": files,
        "paths": paths,
        "arrays": arrays,
        "docs": doc_count,
        "tokens": token_count,
        "tokenizer_sha256": expected_tokenizer_sha,
        "sources": sources,
        "shards": shards,
        "policies": policies,
        "locked_eval_ordinals": np.asarray(hit_ordinals, dtype="<i8"),
        "locked_eval_split_counts": split_counts,
    }


def _load_view(root: dict[str, Any], receipt_path: Path) -> dict[str, Any]:
    receipt, receipt_bytes = _read_json(receipt_path)
    if receipt.get("schema") != VIEW_RECEIPT_SCHEMA:
        raise ValueError("unsupported document-view receipt")
    if receipt.get("split") != "train" or receipt.get("family") != "general":
        raise ValueError("the supplied view must be a train/general document view")
    if receipt.get("root_manifest_sha256") != root["manifest_sha256"]:
        raise ValueError("view receipt was built from a different root manifest")
    if receipt.get("locked_eval_hit_count") != root["locked_eval_split_counts"]["train"]:
        raise ValueError("view receipt locked-eval count disagrees with the root train split")
    if receipt.get("selection_order") != "ascending global document ordinal":
        raise ValueError("view receipt does not declare ordinal-sorted selection")
    if receipt.get("index_dtype") != "little-endian int64 global document ordinal":
        raise ValueError("view receipt has an unsupported index dtype")

    index_path = _safe_child(receipt_path.parent, receipt.get("index_path", ""), "view ordinal index")
    cumulative_path = _safe_child(receipt_path.parent,
                                  receipt.get("cumulative_starts_path", ""),
                                  "view cumulative-start index")
    if _sha256(index_path) != receipt.get("index_sha256"):
        raise ValueError("view ordinal index SHA-256 mismatch")
    if _sha256(cumulative_path) != receipt.get("cumulative_starts_sha256"):
        raise ValueError("view cumulative-start index SHA-256 mismatch")
    try:
        ordinals = np.load(index_path, mmap_mode="r", allow_pickle=False)
        cumulative = np.load(cumulative_path, mmap_mode="r", allow_pickle=False)
    except Exception as exc:
        raise ValueError("invalid view index array") from exc
    if (ordinals.ndim != 1 or ordinals.dtype != np.dtype("<i8") or
            len(ordinals) != receipt.get("index_count") or
            len(ordinals) != receipt.get("document_count") or
            cumulative.shape != ordinals.shape or cumulative.dtype != np.dtype("<i8")):
        raise ValueError("view index shapes or dtypes disagree with receipt")

    target_tokens = receipt.get("target_tokens_by_source")
    if not isinstance(target_tokens, dict) or not target_tokens:
        raise ValueError("view receipt needs target_tokens_by_source for export allocation")
    weights: dict[int, int] = {}
    for raw_id, amount in target_tokens.items():
        try:
            source_id = int(raw_id)
        except (TypeError, ValueError) as exc:
            raise ValueError("view target source IDs must be integers") from exc
        if (str(source_id) != str(raw_id) or source_id not in root["sources"] or
                isinstance(amount, bool) or not isinstance(amount, int) or amount < 0):
            raise ValueError("invalid target_tokens_by_source entry")
        weights[source_id] = amount
    if not any(weights.values()):
        raise ValueError("view target source weights sum to zero")

    previous = -1
    expected_view_samples = 0
    selected_token_sum = 0
    root_lengths = root["arrays"]["length"]
    for first in range(0, len(ordinals), CHUNK_ROWS):
        block = ordinals[first:first + CHUNK_ROWS]
        if len(block) and (int(block[0]) <= previous or int(block[0]) < 0 or
                           int(block[-1]) >= root["docs"] or np.any(block[1:] <= block[:-1])):
            raise ValueError("view ordinals must be strictly increasing and in range")
        if len(block):
            previous = int(block[-1])
            block_lengths = root_lengths[block]
            expected_cumulative = expected_view_samples + np.cumsum(block_lengths - 1, dtype="<i8")
            if not np.array_equal(cumulative[first:first + len(block)], expected_cumulative):
                raise ValueError("view cumulative starts disagree with its sorted root ordinals")
            expected_view_samples = int(expected_cumulative[-1])
            selected_token_sum += int(np.sum(block_lengths, dtype=np.uint64))
    if (isinstance(receipt.get("selected_token_count"), bool) or
            not isinstance(receipt.get("selected_token_count"), int) or
            receipt["selected_token_count"] != selected_token_sum):
        raise ValueError("view receipt selected_token_count disagrees with root spans")
    return {
        "receipt": receipt,
        "receipt_sha256": hashlib.sha256(receipt_bytes).hexdigest(),
        "receipt_path": receipt_path,
        "ordinals": ordinals,
        "cumulative": cumulative,
        "target_tokens_by_source": weights,
    }


def _validate_root_index(root: dict[str, Any], chunk_rows: int = CHUNK_ROWS) -> None:
    arrays = root["arrays"]
    starts, lengths = arrays["start"], arrays["length"]
    cumulative, metadata = (arrays["cumulative"], arrays["metadata"])
    expected_start = 0
    expected_samples = 0
    hit_ordinals = root["locked_eval_ordinals"]
    hit_cursor = 0
    observed_locked = {"train": 0, "val": 0}
    root_holdout_counts = {
        split: {
            sid: {"locked_eval_documents": 0, "persona_documents": 0}
            for sid in root["sources"]
        }
        for split in ("train", "val")
    }

    for first in range(0, root["docs"], chunk_rows):
        end = min(root["docs"], first + chunk_rows)
        start_block = starts[first:end]
        length_block = lengths[first:end]
        rows = metadata[first:end]
        if (np.any(length_block < 2) or int(start_block[0]) != expected_start or
                not np.array_equal(start_block[1:],
                                   expected_start + np.cumsum(length_block[:-1], dtype=np.int64))):
            raise ValueError("root document spans are corrupt or out of ordinal order")
        if not np.array_equal(rows["token_count"].astype(np.uint64), length_block.astype(np.uint64)):
            raise ValueError("metadata token_count disagrees with root spans")
        expected_start = int(start_block[-1]) + int(length_block[-1])
        expected_cumulative = expected_samples + np.cumsum(length_block - 1, dtype="<i8")
        if not np.array_equal(cumulative[first:end], expected_cumulative):
            raise ValueError("root cumulative sample-start index disagrees with spans")
        expected_samples = int(expected_cumulative[-1])

        flags = rows["holdout_flag"]
        if np.any(flags & np.uint8(~0b111 & 0xFF)):
            raise ValueError("root metadata contains an unsupported holdout flag bit")
        source_ids = rows["source_id"]
        shard_ids = rows["shard_id"]
        policy_ids = rows["policy_screen_version"]
        for source_id in np.unique(source_ids):
            if int(source_id) not in root["sources"]:
                raise ValueError("metadata references an unknown source")
        for shard_id in np.unique(shard_ids):
            shard = root["shards"].get(int(shard_id))
            if shard is None:
                raise ValueError("metadata references an unknown shard")
            if np.any((shard_ids == shard_id) & (source_ids != shard["source_id"])):
                raise ValueError("metadata source_id disagrees with shard registry")
        if any(int(policy_id) not in root["policies"] for policy_id in np.unique(policy_ids)):
            raise ValueError("metadata references an unknown policy-screen version")

        flagged = first + np.flatnonzero((flags & LOCKED_EVAL_BIT) != 0)
        expected_hits = hit_ordinals[hit_cursor:hit_cursor + len(flagged)]
        if not np.array_equal(flagged, expected_hits):
            raise ValueError("locked-eval ordinals disagree with metadata holdout bits")
        hit_cursor += len(flagged)
        val = (flags & VAL_BIT) != 0
        locked = (flags & LOCKED_EVAL_BIT) != 0
        observed_locked["train"] += int(np.count_nonzero(locked & ~val))
        observed_locked["val"] += int(np.count_nonzero(locked & val))
        persona = (flags & PERSONA_BIT) != 0
        for source_id in np.unique(source_ids):
            sid = int(source_id)
            source_mask = source_ids == source_id
            root_holdout_counts["train"][sid]["locked_eval_documents"] += int(
                np.count_nonzero(source_mask & locked & ~val))
            root_holdout_counts["val"][sid]["locked_eval_documents"] += int(
                np.count_nonzero(source_mask & locked & val))
            root_holdout_counts["train"][sid]["persona_documents"] += int(
                np.count_nonzero(source_mask & persona & ~val))
            root_holdout_counts["val"][sid]["persona_documents"] += int(
                np.count_nonzero(source_mask & persona & val))

    if expected_start != root["tokens"]:
        raise ValueError("root spans do not cover general.bin")
    if hit_cursor != len(hit_ordinals):
        raise ValueError("locked-eval sidecar includes documents without the locked bit")
    if observed_locked != root["locked_eval_split_counts"]:
        raise ValueError("locked-eval counts disagree with metadata holdout bits")
    root["root_holdout_counts_by_source"] = root_holdout_counts


def _source_counters(source_ids: set[int]) -> dict[int, dict[str, int]]:
    return {
        source_id: {
            "candidate_pool_documents": 0,
            "locked_eval_documents_excluded": 0,
            "persona_documents_excluded": 0,
            "val_split_documents_excluded": 0,
            "excluded_union_documents": 0,
            "eligible_documents": 0,
        }
        for source_id in sorted(source_ids)
    }


def _append_candidates(ord_parts: dict[int, list[np.ndarray]],
                       length_parts: dict[int, list[np.ndarray]],
                       source_ids: np.ndarray, ordinals: np.ndarray,
                       lengths: np.ndarray, mask: np.ndarray) -> None:
    for source_id in np.unique(source_ids[mask]):
        selected = mask & (source_ids == source_id)
        ord_parts[int(source_id)].append(np.asarray(ordinals[selected], dtype="<i8"))
        length_parts[int(source_id)].append(np.asarray(lengths[selected], dtype="<i8"))


def _collect_candidates(root: dict[str, Any], view: dict[str, Any]) -> tuple[
        dict[str, dict[int, np.ndarray]], dict[str, dict[int, np.ndarray]],
        dict[str, dict[int, dict[str, int]]]]:
    source_ids = set(view["target_tokens_by_source"])
    counters = {split: _source_counters(source_ids) for split in ("train", "val")}
    ordinal_parts = {split: {sid: [] for sid in source_ids} for split in ("train", "val")}
    length_parts = {split: {sid: [] for sid in source_ids} for split in ("train", "val")}
    metadata = root["arrays"]["metadata"]
    lengths = root["arrays"]["length"]

    # Train documents are restricted to the caller's sorted view.
    for first in range(0, len(view["ordinals"]), CHUNK_ROWS):
        ords = np.asarray(view["ordinals"][first:first + CHUNK_ROWS], dtype="<i8")
        rows = metadata[ords]
        token_lengths = lengths[ords]
        ids = rows["source_id"]
        unknown = set(int(x) for x in np.unique(ids)) - source_ids
        if unknown:
            raise ValueError(f"train view contains source IDs absent from target weights: {sorted(unknown)}")
        locked = (rows["holdout_flag"] & LOCKED_EVAL_BIT) != 0
        persona = (rows["holdout_flag"] & PERSONA_BIT) != 0
        val = (rows["holdout_flag"] & VAL_BIT) != 0
        eligible = ~(locked | persona | val)
        for source_id in np.unique(ids):
            sid = int(source_id)
            source_mask = ids == source_id
            stats = counters["train"][sid]
            stats["candidate_pool_documents"] += int(np.count_nonzero(source_mask))
            stats["locked_eval_documents_excluded"] += int(np.count_nonzero(source_mask & locked))
            stats["persona_documents_excluded"] += int(np.count_nonzero(source_mask & persona))
            stats["val_split_documents_excluded"] += int(np.count_nonzero(source_mask & val))
            stats["excluded_union_documents"] += int(np.count_nonzero(source_mask & ~eligible))
            stats["eligible_documents"] += int(np.count_nonzero(source_mask & eligible))
        _append_candidates(ordinal_parts["train"], length_parts["train"], ids,
                           ords, token_lengths, eligible)

    # Validation is defined by holdout bit 0 in the root. Its source mixture is
    # allocated from the train view's registered target token weights.
    for first in range(0, root["docs"], CHUNK_ROWS):
        end = min(root["docs"], first + CHUNK_ROWS)
        rows = metadata[first:end]
        token_lengths = lengths[first:end]
        ids = rows["source_id"]
        val = (rows["holdout_flag"] & VAL_BIT) != 0
        locked = (rows["holdout_flag"] & LOCKED_EVAL_BIT) != 0
        persona = (rows["holdout_flag"] & PERSONA_BIT) != 0
        eligible = val & ~locked & ~persona
        source_in_weights = np.isin(ids, np.fromiter(source_ids, dtype=np.uint32))
        # Counts are only for the registered validation split and selected sources.
        for source_id in np.unique(ids[val & source_in_weights]):
            sid = int(source_id)
            source_mask = ids == source_id
            relevant = source_mask & val
            stats = counters["val"][sid]
            stats["candidate_pool_documents"] += int(np.count_nonzero(relevant))
            stats["locked_eval_documents_excluded"] += int(np.count_nonzero(relevant & locked))
            stats["persona_documents_excluded"] += int(np.count_nonzero(relevant & persona))
            stats["excluded_union_documents"] += int(np.count_nonzero(relevant & (locked | persona)))
            stats["eligible_documents"] += int(np.count_nonzero(relevant & ~locked & ~persona))
        _append_candidates(ordinal_parts["val"], length_parts["val"], ids,
                           np.arange(first, end, dtype="<i8"), token_lengths,
                           eligible & source_in_weights)

    candidates: dict[str, dict[int, np.ndarray]] = {"train": {}, "val": {}}
    candidate_lengths: dict[str, dict[int, np.ndarray]] = {"train": {}, "val": {}}
    for split in ("train", "val"):
        for sid in sorted(source_ids):
            oparts = ordinal_parts[split][sid]
            lparts = length_parts[split][sid]
            candidates[split][sid] = np.concatenate(oparts) if oparts else np.empty(0, dtype="<i8")
            candidate_lengths[split][sid] = np.concatenate(lparts) if lparts else np.empty(0, dtype="<i8")
    return candidates, candidate_lengths, counters


def _allocate_budget(budget: int, source_weights: dict[int, int]) -> dict[int, int]:
    total_weight = sum(source_weights.values())
    if budget <= 0 or total_weight <= 0:
        raise ValueError("token budget and view source weights must be positive")
    targets = {sid: (budget * weight) // total_weight for sid, weight in source_weights.items()}
    remainders = {sid: (budget * weight) % total_weight for sid, weight in source_weights.items()}
    leftover = budget - sum(targets.values())
    for sid in sorted(source_weights, key=lambda value: (-remainders[value], value))[:leftover]:
        targets[sid] += 1
    return targets


def _select_source_documents(ordinals: np.ndarray, lengths: np.ndarray, source_id: int,
                             quota: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    if quota == 0:
        return np.empty(0, dtype="<i8"), np.empty(0, dtype="<i8")
    if not len(ordinals) or len(ordinals) != len(lengths):
        raise ValueError(f"source {source_id} has no eligible documents")
    available = int(np.sum(lengths, dtype=np.uint64))
    if available < quota:
        raise ValueError(f"source {source_id} has {available} eligible tokens; needs {quota}")
    source_vector = np.full(len(ordinals), source_id, dtype="<u4")
    priorities = _hash_priorities(ordinals, source_vector, seed)
    order = np.argsort(priorities, kind="stable")
    remaining = quota
    selected_ordinals: list[int] = []
    selected_lengths: list[int] = []
    # Stable randomized first-fit packs whole documents close to the source quota.
    for index in order:
        length = int(lengths[index])
        if length <= remaining:
            selected_ordinals.append(int(ordinals[index]))
            selected_lengths.append(length)
            remaining -= length
            if remaining == 0:
                break
    if remaining > quota * 0.01:
        raise ValueError(
            f"source {source_id} whole-document packing left {remaining} tokens unused "
            f"from its {quota}-token quota (>1%)")
    return (np.asarray(selected_ordinals, dtype="<i8"),
            np.asarray(selected_lengths, dtype="<i8"))


def _adjust_selection_to_exact_budget(selected: dict[int, tuple[np.ndarray, np.ndarray]],
                                      candidates: dict[int, np.ndarray],
                                      candidate_lengths: dict[int, np.ndarray],
                                      budget: int) -> None:
    """Swap whole docs so token-index shards can have exact fixed lengths."""
    current = sum(int(np.sum(lengths, dtype=np.uint64)) for _, lengths in selected.values())
    if current > budget:
        raise ValueError("whole-document selection exceeds the exact train token budget")
    remaining = budget - current
    if remaining == 0:
        return

    # Sort eligible lengths once. Searches prefer same-source swaps to retain
    # view proportions; cross-source swaps are allowed only if needed and the
    # normal 1% relative-share check below still applies.
    sorted_candidates: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    selected_sets = {sid: set(map(int, ords)) for sid, (ords, _) in selected.items()}
    for sid, ords in candidates.items():
        lengths = candidate_lengths[sid]
        order = np.argsort(lengths, kind="stable")
        sorted_candidates[sid] = (lengths[order], ords[order])

    def best_swap(source_ids: list[int], delta_limit: int, same_source_only: bool):
        best = None
        for remove_sid, (remove_ords, remove_lengths) in selected.items():
            for remove_i, (remove_ordinal, remove_length) in enumerate(
                    zip(remove_ords, remove_lengths)):
                old_len = int(remove_length)
                for add_sid in source_ids:
                    if same_source_only and add_sid != remove_sid:
                        continue
                    sorted_lens, sorted_ords = sorted_candidates[add_sid]
                    lo = int(np.searchsorted(sorted_lens, old_len, side="right"))
                    hi = int(np.searchsorted(sorted_lens, old_len + delta_limit, side="right"))
                    pos = hi - 1
                    while pos >= lo:
                        new_len = int(sorted_lens[pos])
                        delta = new_len - old_len
                        if best is not None and delta < best["delta"]:
                            break
                        length_lo = int(np.searchsorted(sorted_lens, new_len, side="left"))
                        found_ordinal = None
                        for candidate_i in range(pos, length_lo - 1, -1):
                            candidate_ordinal = int(sorted_ords[candidate_i])
                            if candidate_ordinal not in selected_sets[add_sid]:
                                found_ordinal = candidate_ordinal
                                break
                        if found_ordinal is not None:
                            proposal = {
                                "remove_sid": remove_sid,
                                "remove_i": remove_i,
                                "remove_ordinal": int(remove_ordinal),
                                "remove_length": old_len,
                                "add_sid": add_sid,
                                "add_ordinal": found_ordinal,
                                "add_length": new_len,
                                "delta": delta,
                            }
                            if best is None or delta > best["delta"]:
                                best = proposal
                            if delta == delta_limit:
                                return best
                        pos = length_lo - 1
        return best

    all_sources = sorted(selected)
    for _ in range(1024):
        if remaining == 0:
            return
        swap = best_swap(all_sources, remaining, same_source_only=True)
        if swap is None:
            swap = best_swap(all_sources, remaining, same_source_only=False)
        if swap is None or swap["delta"] <= 0:
            raise ValueError(
                f"cannot pack whole documents to the exact train budget; {remaining} tokens remain")
        remove_sid = swap["remove_sid"]
        add_sid = swap["add_sid"]
        remove_ords, remove_lengths = selected[remove_sid]
        remove_i = swap["remove_i"]
        ord_values = remove_ords.tolist()
        len_values = remove_lengths.tolist()
        ord_values.pop(remove_i)
        len_values.pop(remove_i)
        selected_sets[remove_sid].remove(swap["remove_ordinal"])
        if remove_sid == add_sid:
            ord_values.append(swap["add_ordinal"])
            len_values.append(swap["add_length"])
            selected[remove_sid] = (np.asarray(ord_values, dtype="<i8"),
                                    np.asarray(len_values, dtype="<i8"))
            selected_sets[add_sid].add(swap["add_ordinal"])
        else:
            selected[remove_sid] = (np.asarray(ord_values, dtype="<i8"),
                                    np.asarray(len_values, dtype="<i8"))
            add_ords, add_lengths = selected[add_sid]
            selected[add_sid] = (
                np.append(add_ords, np.int64(swap["add_ordinal"])),
                np.append(add_lengths, np.int64(swap["add_length"])),
            )
            selected_sets[add_sid].add(swap["add_ordinal"])
        remaining -= int(swap["delta"])
    raise ValueError("exact train budget adjustment exceeded 1024 whole-document swaps")


def _select_documents(root: dict[str, Any], candidates: dict[str, dict[int, np.ndarray]],
                      candidate_lengths: dict[str, dict[int, np.ndarray]],
                      view_weights: dict[int, int], budgets: dict[str, int], seed: int):
    selected: dict[str, dict[int, tuple[np.ndarray, np.ndarray]]] = {"train": {}, "val": {}}
    targets: dict[str, dict[int, int]] = {}
    for split in ("train", "val"):
        targets[split] = _allocate_budget(budgets[split], view_weights)
        split_seed = seed if split == "train" else seed ^ 0x9E3779B97F4A7C15
        for sid, quota in targets[split].items():
            ords, lengths = _select_source_documents(
                candidates[split][sid], candidate_lengths[split][sid], sid, quota, split_seed)
            selected[split][sid] = (ords, lengths)

    if budgets["train"] % TRAIN_SHARD_TOKENS:
        raise ValueError(
            f"train token budget must be a multiple of {TRAIN_SHARD_TOKENS:,} tokens")
    _adjust_selection_to_exact_budget(selected["train"], candidates["train"],
                                      candidate_lengths["train"], budgets["train"])

    records: list[dict[str, int | str]] = []
    for split in ("train", "val"):
        for sid in sorted(selected[split]):
            ords, expected_lengths = selected[split][sid]
            if not len(ords):
                continue
            order = np.argsort(ords, kind="stable")
            ords = ords[order]
            expected_lengths = expected_lengths[order]
            if np.any(ords[1:] == ords[:-1]):
                raise ValueError(f"duplicate selected document ordinal in {split}")
            actual_lengths = root["arrays"]["length"][ords]
            rows = root["arrays"]["metadata"][ords]
            if not np.array_equal(actual_lengths, expected_lengths):
                raise ValueError("selected document length changed during export planning")
            for ordinal, length, row in zip(ords, actual_lengths, rows):
                flags = int(row["holdout_flag"])
                if flags & (LOCKED_EVAL_BIT | PERSONA_BIT):
                    raise ValueError("internal error: flagged document selected for export")
                if split == "train" and flags & VAL_BIT:
                    raise ValueError("internal error: validation document selected for train")
                if split == "val" and not flags & VAL_BIT:
                    raise ValueError("internal error: non-validation document selected for val")
                records.append({
                    "ordinal": int(ordinal),
                    "split": split,
                    "source_id": sid,
                    "shard_id": int(row["shard_id"]),
                    "start": int(root["arrays"]["start"][ordinal]),
                    "length": int(length),
                })

    train_ordinals = {int(row["ordinal"]) for row in records if row["split"] == "train"}
    if any(row["split"] == "val" and int(row["ordinal"]) in train_ordinals for row in records):
        raise ValueError("train and validation exports overlap")
    records.sort(key=lambda row: int(row["ordinal"]))

    actual: dict[str, dict[int, dict[str, int]]] = {"train": {}, "val": {}}
    for split in ("train", "val"):
        for sid in sorted(view_weights):
            actual[split][sid] = {"tokens": 0, "documents": 0}
    for row in records:
        tally = actual[str(row["split"])][int(row["source_id"])]
        tally["tokens"] += int(row["length"])
        tally["documents"] += 1
    for split in ("train", "val"):
        total_tokens = sum(value["tokens"] for value in actual[split].values())
        if total_tokens <= 0 or total_tokens > budgets[split]:
            raise ValueError(f"{split} output is empty or exceeds its whole-document token budget")
        total_weight = sum(view_weights.values())
        for sid, weight in view_weights.items():
            expected_share = weight / total_weight
            actual_share = actual[split][sid]["tokens"] / total_tokens
            if expected_share == 0:
                if actual_share != 0:
                    raise ValueError(f"{split} source {sid} has tokens but no view weight")
            elif abs(actual_share - expected_share) / expected_share > 0.01:
                raise ValueError(
                    f"{split} source {sid} share {actual_share:.8%} is more than 1% "
                    f"relative to view share {expected_share:.8%}")
    return records, targets, actual


def _write_spans(directory: Path, split: str, records: list[dict[str, int | str]]) -> None:
    rows = [row for row in records if row["split"] == split]
    lengths = np.asarray([int(row["length"]) for row in rows], dtype="<i8")
    starts = np.empty(len(lengths), dtype="<i8")
    if len(lengths):
        starts[0] = 0
        if len(lengths) > 1:
            starts[1:] = np.cumsum(lengths[:-1], dtype="<i8")
    np.save(directory / f"{split}.doc_spans.start.npy", starts, allow_pickle=False)
    np.save(directory / f"{split}.doc_spans.length.npy", lengths, allow_pickle=False)


def _escape_table(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ").replace("\r", " ")


def _license_notes(source: dict[str, Any]) -> str:
    name = source["name"].lower()
    license_text = source["license"]
    if "cosmopedia" in name:
        return "Registry identifies this as generated by Mixtral-8x7B-Instruct; registry records ODC-BY."
    if "wikipedia" in name:
        return "Wikipedia text; CC BY-SA attribution requirement applies."
    if "generator" in license_text.lower() or "generated" in license_text.lower():
        return license_text
    return "No generator note recorded in the root source registry."


def _write_licenses(path: Path, sources: dict[int, dict[str, Any]],
                    used_source_ids: set[int]) -> None:
    lines = [
        "# Licenses and provenance",
        "",
        "This export contains token IDs selected from the root's registered public research datasets.",
        "The table uses source names, revisions, and license labels copied from the root build registry.",
        "",
        "| Source | Registry license | Revision | Generator / notes |",
        "|---|---|---|---|",
    ]
    for sid in sorted(used_source_ids):
        source = sources[sid]
        lines.append("| " + " | ".join(_escape_table(str(value)) for value in (
            source["name"], source["license"], source["revision"], _license_notes(source))) + " |")
    lines.extend([
        "",
        "Cosmopedia is recorded by the source registry as an ODC-BY corpus generated by Mixtral-8x7B-Instruct.",
        "Wikipedia is recorded as CC BY-SA 3.0 plus GFDL; the CC BY-SA attribution requirement applies.",
        "",
        "Web-derived text is third-party copyrighted material released in public research datasets.",
        "",
        "This file has no document-level text, URLs, or per-document metadata. Per-source and per-shard registry provenance is in export_manifest.json.",
        "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")


def _stream_selected_documents(root: dict[str, Any], records: list[dict[str, int | str]],
                               output_dir: Path, read_chunk_bytes: int,
                               expected_train_tokens: int,
                               shard_tokens: int = TRAIN_SHARD_TOKENS
                               ) -> tuple[str, list[dict[str, Any]], dict[str, Any]]:
    if read_chunk_bytes < 2 or read_chunk_bytes % 2:
        raise ValueError("read chunk size must be a positive even number of bytes")
    if shard_tokens <= 0 or expected_train_tokens % shard_tokens:
        raise ValueError("train token budget must contain complete fixed-size shards")
    digest = hashlib.sha256()
    prefix_digest = hashlib.sha256()
    cursor_tokens = 0
    record_index = 0
    val_path = output_dir / "val.bin"
    shard_info: list[dict[str, Any]] = []
    train_tokens_written = 0
    shard_index = -1
    shard_tokens_written = 0
    shard_digest = None
    train_out = None

    def open_next_shard():
        nonlocal shard_index, shard_tokens_written, shard_digest, train_out
        if train_out is not None:
            train_out.flush()
            os.fsync(train_out.fileno())
            train_out.close()
            shard_info.append({
                "filename": f"train_{shard_index:04d}.bin",
                "token_count": shard_tokens_written,
                "sha256": shard_digest.hexdigest(),
                "cumulative_tokens": train_tokens_written,
            })
        shard_index += 1
        shard_tokens_written = 0
        shard_digest = hashlib.sha256()
        train_out = (output_dir / f"train_{shard_index:04d}.bin").open("wb")

    def write_train(data: bytes) -> None:
        nonlocal train_tokens_written, shard_tokens_written
        offset = 0
        while offset < len(data):
            if train_out is None or shard_tokens_written == shard_tokens:
                open_next_shard()
            remaining_in_shard_bytes = (shard_tokens - shard_tokens_written) * 2
            count = min(len(data) - offset, remaining_in_shard_bytes)
            if count % 2:
                raise ValueError("train shard split would divide a uint16 token")
            piece = data[offset:offset + count]
            train_out.write(piece)
            shard_digest.update(piece)
            if shard_index < PREFIX_650M_SHARDS:
                prefix_digest.update(piece)
            written_tokens = count // 2
            offset += count
            shard_tokens_written += written_tokens
            train_tokens_written += written_tokens

    with val_path.open("wb") as val_out, root["paths"]["tokens"].open("rb") as source:
        while True:
            block = source.read(read_chunk_bytes)
            if not block:
                break
            digest.update(block)
            if len(block) % 2:
                raise ValueError("general.bin contains an incomplete uint16 token")
            block_end = cursor_tokens + len(block) // 2
            while record_index < len(records):
                record = records[record_index]
                start = int(record["start"])
                end = start + int(record["length"])
                if start >= block_end:
                    break
                if end <= cursor_tokens:
                    raise ValueError("selected root document was skipped by the sequential reader")
                overlap_start = max(start, cursor_tokens)
                overlap_end = min(end, block_end)
                if overlap_start < overlap_end:
                    lo = (overlap_start - cursor_tokens) * 2
                    hi = (overlap_end - cursor_tokens) * 2
                    selected_bytes = block[lo:hi]
                    if record["split"] == "train":
                        write_train(selected_bytes)
                    else:
                        val_out.write(selected_bytes)
                if overlap_end == end:
                    record_index += 1
                else:
                    break  # The same whole document continues in the next block.
            cursor_tokens = block_end
        val_out.flush()
        os.fsync(val_out.fileno())
    if train_out is not None:
        train_out.flush()
        os.fsync(train_out.fileno())
        train_out.close()
        shard_info.append({
            "filename": f"train_{shard_index:04d}.bin",
            "token_count": shard_tokens_written,
            "sha256": shard_digest.hexdigest(),
            "cumulative_tokens": train_tokens_written,
        })
    if cursor_tokens != root["tokens"] or record_index != len(records):
        raise ValueError("sequential read did not cover the root or all selected documents")
    expected_sha = _manifest_sha(root["files"], "general.bin")
    if digest.hexdigest() != expected_sha:
        raise ValueError("general.bin SHA-256 disagrees with root build manifest")
    if train_tokens_written != expected_train_tokens:
        raise ValueError(
            f"train stream wrote {train_tokens_written} tokens; expected {expected_train_tokens}")
    if any(item["token_count"] != shard_tokens for item in shard_info):
        raise ValueError("one or more train shards did not reach the required exact token count")
    if train_out is None or len(shard_info) != expected_train_tokens // shard_tokens:
        raise ValueError("train shard count disagrees with exact budget")
    prefix_available = len(shard_info) >= PREFIX_650M_SHARDS
    prefix_650m: dict[str, Any] = {
        "shards": PREFIX_650M_SHARDS,
        "tokens": PREFIX_650M_TOKENS,
        "sha256": prefix_digest.hexdigest() if prefix_available else None,
        "available": prefix_available,
    }
    if not prefix_available:
        prefix_650m["reason"] = (
            f"export contains {len(shard_info)} train shards, fewer than {PREFIX_650M_SHARDS}")
    return digest.hexdigest(), shard_info, prefix_650m


def _build_manifest(root: dict[str, Any], view: dict[str, Any], records: list[dict[str, int | str]],
                    counters: dict[str, dict[int, dict[str, int]]], targets: dict[str, dict[int, int]],
                    actual: dict[str, dict[int, dict[str, int]]], budgets: dict[str, int],
                    output_dir: Path, input_general_sha256: str, seed: int,
                    train_shards: list[dict[str, Any]],
                    prefix_650m: dict[str, Any]) -> dict[str, Any]:
    sources = root["sources"]
    used_source_ids = {int(row["source_id"]) for row in records}
    per_source = {}
    total_view_weight = sum(view["target_tokens_by_source"].values())
    for sid in sorted(view["target_tokens_by_source"]):
        source = sources[sid]
        per_source[str(sid)] = {
            "name": source["name"],
            "train": {
                **actual["train"][sid],
                "target_tokens": targets["train"][sid],
                "view_target_share": view["target_tokens_by_source"][sid] / total_view_weight,
                "actual_token_share": actual["train"][sid]["tokens"] /
                                      sum(item["tokens"] for item in actual["train"].values()),
                **counters["train"][sid],
                "locked_eval_documents_in_root_split":
                    root["root_holdout_counts_by_source"]["train"][sid]["locked_eval_documents"],
                "persona_documents_in_root_split":
                    root["root_holdout_counts_by_source"]["train"][sid]["persona_documents"],
            },
            "val": {
                **actual["val"][sid],
                "target_tokens": targets["val"][sid],
                "view_target_share": view["target_tokens_by_source"][sid] / total_view_weight,
                "actual_token_share": actual["val"][sid]["tokens"] /
                                      sum(item["tokens"] for item in actual["val"].values()),
                **counters["val"][sid],
                "locked_eval_documents_in_root_split":
                    root["root_holdout_counts_by_source"]["val"][sid]["locked_eval_documents"],
                "persona_documents_in_root_split":
                    root["root_holdout_counts_by_source"]["val"][sid]["persona_documents"],
            },
        }
        for split in ("train", "val"):
            expected_share = per_source[str(sid)][split]["view_target_share"]
            actual_share = per_source[str(sid)][split]["actual_token_share"]
            per_source[str(sid)][split]["relative_share_error"] = (
                abs(actual_share - expected_share) / expected_share if expected_share else 0.0)

    shard_counts: dict[int, dict[str, int]] = defaultdict(lambda: {"documents": 0, "tokens": 0})
    for row in records:
        tally = shard_counts[int(row["shard_id"])]
        tally["documents"] += 1
        tally["tokens"] += int(row["length"])
    provenance = []
    for sid in sorted(used_source_ids):
        source = sources[sid]
        source_shards = []
        for shard_id in sorted(shard_counts):
            shard = root["shards"][shard_id]
            if shard["source_id"] != sid:
                continue
            source_shards.append({
                "filename": shard["filename"],
                "lfs_sha256": shard["lfs_sha256"],
                **shard_counts[shard_id],
            })
        provenance.append({
            "source_id": sid,
            "source": source["name"],
            "license": source["license"],
            "revision": source["revision"],
            "shards": source_shards,
        })

    output_files = {}
    for path in sorted(output_dir.iterdir()):
        if path.is_file() and path.name != "export_manifest.json":
            output_files[path.name] = {"bytes": path.stat().st_size, "sha256": _sha256(path)}
    payload_bytes = sum(row["bytes"] for row in output_files.values())
    totals = {}
    for split in ("train", "val"):
        split_records = [row for row in records if row["split"] == split]
        total_tokens = sum(int(row["length"]) for row in split_records)
        totals[split] = {
            "token_budget": budgets[split],
            "tokens": total_tokens,
            "documents": len(split_records),
            "bytes": total_tokens * 2,
        }

    view_receipt = view["receipt"]
    view_summary = {
        "schema": "t64-document-view-spec-v1",
        "spec_sha256": view_receipt.get("spec_sha256"),
        "spec_sha256_kind": view_receipt.get("spec_sha256_kind"),
        "split": view_receipt.get("split"),
        "family": view_receipt.get("family"),
        "algorithm": view_receipt.get("algorithm"),
        "selection_order": view_receipt.get("selection_order"),
        "persona_marker": view_receipt.get("persona_marker"),
        "target_tokens_by_source": {
            str(sid): amount for sid, amount in sorted(view["target_tokens_by_source"].items())
        },
    }
    manifest = {
        "schema": EXPORT_SCHEMA,
        "root": {
            "path_name": root["path"].name,
            "build_manifest_sha256": root["manifest_sha256"],
            "input_general_bin_sha256": input_general_sha256,
        },
        "view": {
            "receipt_sha256": view["receipt_sha256"],
            "spec": view_summary,
        },
        "selection": {
            "algorithm": "splitmix64-first-fit-whole-documents-with-exact-budget-swaps-v1",
            "seed": seed,
            "train_source_weights_from": "view receipt target_tokens_by_source",
            "holdout_flag_masks": {"val_split": 1, "locked_eval": 2, "persona": 4},
            "val_rule": "mask 1 must be set; masks 2 and 4 must be clear",
            "train_rule": "mask 1 must be clear; masks 2 and 4 must be clear",
            "source_share_tolerance_relative": 0.01,
            "document_order": "ascending global document ordinal",
        },
        "training_sharding": {
            "tokens_per_shard": TRAIN_SHARD_TOKENS,
            "boundary_unit": "global token index",
            "document_spans": "global train token offsets; a document may cross a shard boundary",
        },
        "tokenizer": {
            "vocab_size": 8192,
            "dtype": "uint16",
            "sha256": root["tokenizer_sha256"],
        },
        "outputs": totals,
        "train_shards": train_shards,
        "prefix_650M": prefix_650m,
        "sources": per_source,
        "view_preexcluded_locked_eval_documents": view["receipt"].get("locked_eval_hit_count", 0),
        "source_shard_provenance": provenance,
        "output_file_sha256": output_files,
        "sha256_scope": "All payload and license files; export_manifest.json is excluded from its own hash map.",
        "privacy": {
            "token_ids_only": True,
            "raw_document_text_included": False,
            "urls_included": False,
            "per_document_metadata_included": False,
        },
        "total_payload_bytes": payload_bytes,
        "total_size_scope": "payload and license files; export_manifest.json excluded",
        "total_size_bytes": payload_bytes,
        "total_size_gb": payload_bytes / 1_000_000_000,
    }
    return manifest


def export_view_slice(root_path: Path, view_receipt_path: Path, tokenizer_path: Path,
                      output_path: Path, train_tokens: int, val_tokens: int,
                      seed: int = 20261020, read_chunk_bytes: int = DEFAULT_READ_CHUNK_BYTES) -> dict[str, Any]:
    if train_tokens <= 0 or val_tokens <= 0:
        raise ValueError("train and val token budgets must be positive")
    if seed < 0 or seed > 0xFFFFFFFFFFFFFFFF:
        raise ValueError("seed must fit uint64")
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError(f"create-only output already exists: {output_path}")
    if not output_path.parent.is_dir() or output_path.parent.is_symlink():
        raise ValueError("output parent directory must already exist and may not be a symlink")
    root = _load_root(root_path, tokenizer_path)
    view = _load_view(root, view_receipt_path)
    _validate_root_index(root)
    if train_tokens % TRAIN_SHARD_TOKENS:
        raise ValueError(
            f"train token budget must be a multiple of {TRAIN_SHARD_TOKENS:,} tokens")
    candidates, candidate_lengths, counters = _collect_candidates(root, view)
    budgets = {"train": train_tokens, "val": val_tokens}
    records, targets, actual = _select_documents(
        root, candidates, candidate_lengths, view["target_tokens_by_source"], budgets, seed)

    # Build in a fresh sibling directory and publish with one rename. Existing
    # outputs are never overwritten; a failed export removes only its own temp.
    temporary = Path(tempfile.mkdtemp(prefix=f".{output_path.name}.tmp.",
                                      dir=str(output_path.parent)))
    try:
        input_general_sha256, train_shards, prefix_650m = _stream_selected_documents(
            root, records, temporary, read_chunk_bytes, train_tokens,
            shard_tokens=TRAIN_SHARD_TOKENS)
        _write_spans(temporary, "train", records)
        _write_spans(temporary, "val", records)
        used_sources = {int(row["source_id"]) for row in records}
        _write_licenses(temporary / "LICENSES_AND_PROVENANCE.md", root["sources"], used_sources)

        manifest = _build_manifest(root, view, records, counters, targets, actual,
                                   budgets, temporary,
                                   input_general_sha256, seed, train_shards, prefix_650m)
        manifest_path = temporary / "export_manifest.json"
        manifest_bytes = _pretty_json(manifest)
        manifest_path.write_bytes(manifest_bytes)
        with manifest_path.open("r+b") as stream:  # Windows: fsync needs a writable handle
            os.fsync(stream.fileno())
        actual_payload = sum(path.stat().st_size for path in temporary.iterdir()
                             if path.is_file() and path.name != "export_manifest.json")
        if actual_payload != manifest["total_size_bytes"]:
            raise ValueError("export manifest payload size does not match output files")
        if output_path.exists() or output_path.is_symlink():
            raise FileExistsError(f"create-only output appeared during export: {output_path}")
        os.rename(temporary, output_path)
    except BaseException:
        if temporary.exists() and not temporary.is_symlink():
            shutil.rmtree(temporary)
        raise

    published_manifest = json.loads((output_path / "export_manifest.json").read_text(encoding="utf-8"))
    published_manifest["export_manifest_sha256"] = _sha256(output_path / "export_manifest.json")
    return published_manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="immutable superset root")
    parser.add_argument("--view-receipt", type=Path, required=True,
                        help="train/general document-view receipt JSON")
    parser.add_argument("--tokenizer", type=Path, required=True,
                        help="directory containing tokenizer.json or the file itself")
    parser.add_argument("--output", type=Path, required=True,
                        help="new output directory; an existing path is rejected")
    parser.add_argument("--train-tokens", type=int, required=True)
    parser.add_argument("--val-tokens", type=int, required=True)
    parser.add_argument("--seed", type=int, default=20261020)
    parser.add_argument("--read-chunk-mib", type=int, default=64)
    args = parser.parse_args(argv)
    result = export_view_slice(
        args.root, args.view_receipt, args.tokenizer, args.output,
        args.train_tokens, args.val_tokens, seed=args.seed,
        read_chunk_bytes=args.read_chunk_mib << 20)
    print(json.dumps({
        "output": str(args.output),
        "train_tokens": result["outputs"]["train"]["tokens"],
        "train_documents": result["outputs"]["train"]["documents"],
        "val_tokens": result["outputs"]["val"]["tokens"],
        "val_documents": result["outputs"]["val"]["documents"],
        "total_size_gb": result["total_size_gb"],
        "export_manifest_sha256": result["export_manifest_sha256"],
    }, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
