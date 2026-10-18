#!/usr/bin/env python3
"""Build a deterministic, memory-bounded view over a screened document superset.

The source corpus is immutable. A view is a sorted int64 array of global
document ordinals plus a cumulative sample-start array and a receipt. No token
files or metadata rows are copied into the view.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np


VIEW_SCHEMA = "t64-document-view-spec-v1"
VIEW_RECEIPT_SCHEMA = "t64-document-view-receipt-v1"
VIEW_ALGORITHM = "splitmix64-pps-token-budget-v1"
METADATA_DTYPE = np.dtype([
    ("source_id", "<u4"),
    ("shard_id", "<u4"),
    ("source_group_id", "<u4"),
    ("quality_score", "<f4"),
    ("quality_int", "u1"),
    ("policy_screen_version", "<u2"),
    ("near_dup_cluster_id", "<u8"),
    ("token_count", "<u4"),
    ("holdout_flag", "u1"),
    ("fasttext_score", "<f4"),
    ("language_score", "<f4"),
], align=False)
CHUNK_ROWS = 262_144


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _canonical_json(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, separators=(",", ":"),
                        ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def _manifest_file_sha(files: dict[str, Any], name: str) -> str | None:
    entry = files.get(name)
    if isinstance(entry, str):  # Accept early v1 fixtures; production manifests use sha256/bytes records.
        return entry
    if isinstance(entry, dict):
        return entry.get("sha256")
    return None


def _locked_eval_ordinals(root: Path, manifest: dict[str, Any], doc_count: int) -> np.ndarray:
    contract = manifest["locked_eval"]
    hits_name = contract.get("hits_file")
    if not isinstance(hits_name, str) or not hits_name:
        raise ValueError("locked-eval contract must name its hit sidecar")
    relative = Path(hits_name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("locked-eval hit sidecar path must stay inside the corpus root")
    hits_path = root / relative
    if not hits_path.is_file() or hits_path.is_symlink():
        raise ValueError("locked-eval hit sidecar is missing or invalid")
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise ValueError("manifest files must map paths to SHA-256 values")
    expected_sha = _manifest_file_sha(files, relative.as_posix())
    if not isinstance(expected_sha, str) or _sha256(hits_path) != expected_sha:
        raise ValueError("locked-eval hit sidecar hash disagrees with the root manifest")
    try:
        hit_rows = json.loads(hits_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise ValueError("invalid locked-eval hit sidecar") from exc
    if not isinstance(hit_rows, dict):
        raise ValueError("locked-eval hit sidecar must contain an object")
    raw_ordinals = hit_rows.get("doc_ordinals")
    if not isinstance(raw_ordinals, list):
        raise ValueError("locked-eval hit sidecar must list document ordinals")
    previous = -1
    for value in raw_ordinals:
        if (isinstance(value, bool) or not isinstance(value, int) or
                value <= previous or value >= doc_count):
            raise ValueError("locked-eval document ordinals must be sorted, unique, and in range")
        previous = value
    if len(raw_ordinals) != contract["total_hit_count"]:
        raise ValueError("locked-eval hit sidecar count disagrees with the root manifest")
    raw_shas = hit_rows.get("doc_sha256")
    if (not isinstance(raw_shas, list) or any(not isinstance(value, str) or len(value) != 64
                                              for value in raw_shas) or
            raw_shas != sorted(set(raw_shas))):
        raise ValueError("locked-eval hit sidecar SHA list must be sorted and unique")
    try:
        for value in raw_shas:
            bytes.fromhex(value)
    except ValueError as exc:
        raise ValueError("locked-eval hit sidecar contains a non-hex SHA-256") from exc
    digest = hashlib.sha256("\n".join(raw_shas).encode("utf-8")).hexdigest()
    if digest != contract["exclusion_set_sha256"]:
        raise ValueError("locked-eval exclusion-set SHA disagrees with the hit sidecar")
    return np.asarray(raw_ordinals, dtype="<i8")


def _binary_paths(root: Path, split: str, family: str) -> dict[str, Path]:
    prefix = family if (root / f"{family}.bin").is_file() else f"{split}_{family}"
    stem = root / f"{prefix}.doc_spans"
    return {
        "tokens": root / f"{prefix}.bin",
        "start": Path(str(stem) + ".start.npy"),
        "length": Path(str(stem) + ".length.npy"),
        "cumulative": Path(str(stem) + ".cumulative_starts.npy"),
        "metadata": Path(str(stem) + ".metadata.npy"),
        "sha256": Path(str(stem) + ".sha256.bin"),
    }


def _load_root(root: Path) -> tuple[dict[str, Any], Path, str]:
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("invalid corpus root")
    manifest_path = root / "build_manifest.json"
    if not manifest_path.is_file() or manifest_path.is_symlink():
        raise ValueError("missing trusted build_manifest.json")
    try:
        manifest_bytes = manifest_path.read_bytes()
        manifest = json.loads(manifest_bytes)
    except Exception as exc:
        raise ValueError("invalid corpus build manifest") from exc
    if (not isinstance(manifest, dict) or
            manifest.get("schema") != "t64-document-superset-root-v1" or
            manifest.get("pretrain_only") is not True):
        raise ValueError("view builder currently requires a pretrain_only root")
    tokenizer = manifest.get("tokenizer")
    if not isinstance(tokenizer, dict) or tokenizer.get("vocab_size") != 8192 or tokenizer.get("dtype") != "uint16":
        raise ValueError("superset root must declare the frozen 8192-token uint16 tokenizer")
    index_schema = manifest.get("document_index")
    if not isinstance(index_schema, dict) or index_schema.get("schema") != "t64-document-binary-index-v1":
        raise ValueError("superset root must declare the frozen binary document-index schema")
    registries = manifest.get("registries")
    if not isinstance(registries, dict):
        raise ValueError("manifest is missing registry tables")
    for key in ("sources", "shards", "policy_screens", "source_groups"):
        if key not in registries:
            raise ValueError("manifest registry missing: " + key)
    locked_eval = manifest.get("locked_eval")
    if not isinstance(locked_eval, dict) or locked_eval.get("schema") != "t64-locked-eval-scan-v1":
        raise ValueError("superset root is missing the locked-eval scan contract")
    exclusion_sha = locked_eval.get("exclusion_set_sha256")
    if not isinstance(exclusion_sha, str) or len(exclusion_sha) != 64:
        raise ValueError("locked-eval contract needs an exclusion-set SHA-256")
    try:
        bytes.fromhex(exclusion_sha)
    except ValueError as exc:
        raise ValueError("locked-eval exclusion-set SHA-256 is not hexadecimal") from exc
    split_hits = locked_eval.get("split_hit_counts")
    if (not isinstance(split_hits, dict) or set(split_hits) != {"train", "val"} or
            any(isinstance(split_hits[name], bool) or not isinstance(split_hits[name], int) or
                split_hits[name] < 0 for name in ("train", "val"))):
        raise ValueError("locked-eval split_hit_counts must contain nonnegative train and val counts")
    total_hits = locked_eval.get("total_hit_count")
    if (isinstance(total_hits, bool) or not isinstance(total_hits, int) or total_hits < 0 or
            total_hits != split_hits["train"] + split_hits["val"]):
        raise ValueError("locked-eval total_hit_count disagrees with split_hit_counts")
    return manifest, manifest_path, hashlib.sha256(manifest_bytes).hexdigest()


def _registry_maps(manifest: dict[str, Any]):
    registries = manifest["registries"]

    def rows(key: str, id_key: str, max_id: int) -> dict[int, dict[str, Any]]:
        raw = registries[key]
        if not isinstance(raw, list):
            raise ValueError(f"manifest registry {key} must be a list")
        result = {}
        for row in raw:
            if not isinstance(row, dict):
                raise ValueError(f"invalid row in manifest registry {key}")
            value = row.get(id_key)
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= max_id:
                raise ValueError(f"invalid {id_key} in manifest registry {key}")
            if value in result:
                raise ValueError(f"duplicate {id_key} in manifest registry {key}")
            result[value] = row
        return result

    sources = rows("sources", "source_id", 0xFFFFFFFF)
    shards = rows("shards", "shard_id", 0xFFFFFFFF)
    policies = rows("policy_screens", "policy_screen_version", 0xFFFF)
    for row in shards.values():
        if isinstance(row.get("source_id"), bool) or not isinstance(row.get("source_id"), int) or row.get("source_id") not in sources:
            raise ValueError("shard registry references an unknown source_id")
        if not isinstance(row.get("filename"), str) or not isinstance(row.get("lfs_sha256"), str) or len(row["lfs_sha256"]) != 64:
            raise ValueError("shard registry rows need filename and LFS SHA-256")
        try:
            bytes.fromhex(row["lfs_sha256"])
        except ValueError as exc:
            raise ValueError("shard registry LFS SHA-256 is not hexadecimal") from exc
    for row in sources.values():
        if not isinstance(row.get("license"), str) or not isinstance(row.get("revision"), str):
            raise ValueError("source registry rows need license and pinned revision")
    for row in policies.values():
        for key in ("rule_module_sha256", "marker_list_sha256"):
            if not isinstance(row.get(key), str) or len(row[key]) != 64:
                raise ValueError("policy-screen registry rows need both SHA-256 values")
            try:
                bytes.fromhex(row[key])
            except ValueError as exc:
                raise ValueError("policy-screen SHA-256 is not hexadecimal") from exc
    group_registry = registries["source_groups"]
    if not isinstance(group_registry, dict):
        raise ValueError("source_groups registry must be an object")
    if not isinstance(group_registry.get("path"), str) or not isinstance(group_registry.get("sha256"), str):
        raise ValueError("source_groups registry needs path and SHA-256")
    if len(group_registry["sha256"]) != 64:
        raise ValueError("invalid source_groups SHA-256")
    try:
        bytes.fromhex(group_registry["sha256"])
    except ValueError as exc:
        raise ValueError("source_groups SHA-256 is not hexadecimal") from exc
    return sources, shards, policies, group_registry


def _normalize_spec(spec: dict[str, Any]) -> tuple[dict[str, Any], str, list[dict[str, Any]], dict[int, dict[str, Any]]]:
    if not isinstance(spec, dict) or spec.get("schema") != VIEW_SCHEMA:
        raise ValueError("unsupported document-view specification")
    split = spec.get("split")
    if split not in ("train", "val"):
        raise ValueError("view split must be train or val")
    token_budget = spec.get("token_budget")
    seed = spec.get("seed")
    if isinstance(token_budget, bool) or not isinstance(token_budget, int) or token_budget <= 0:
        raise ValueError("token_budget must be a positive integer")
    if token_budget > 0x7FFFFFFFFFFFFFFF:
        raise ValueError("token_budget exceeds int64 sample-index capacity")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed <= 0xFFFFFFFFFFFFFFFF:
        raise ValueError("seed must be an unsigned 64-bit integer")
    if spec.get("persona_marker") not in ("include", "exclude"):
        raise ValueError("persona_marker must explicitly be include or exclude")
    source_rows = spec.get("sources")
    if not isinstance(source_rows, list) or not source_rows:
        raise ValueError("sources must be a nonempty array")
    sources = []
    seen = set()
    for row in source_rows:
        if not isinstance(row, dict):
            raise ValueError("source selections must be objects")
        source_id = row.get("source_id")
        weight = row.get("weight")
        minimum_policy = row.get("min_policy_screen_version")
        if isinstance(source_id, bool) or not isinstance(source_id, int) or not 0 <= source_id <= 0xFFFFFFFF:
            raise ValueError("source_id must be uint32")
        if source_id in seen:
            raise ValueError("duplicate source_id in view")
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight <= 0:
            raise ValueError("source weight must be finite and positive")
        if (isinstance(minimum_policy, bool) or not isinstance(minimum_policy, int) or
                not 0 <= minimum_policy <= 0xFFFF):
            raise ValueError("each source needs a uint16 minimum policy-screen version")
        sources.append({"source_id": source_id, "weight": float(weight),
                        "min_policy_screen_version": minimum_policy})
        seen.add(source_id)
    if not math.isfinite(sum(row["weight"] for row in sources)):
        raise ValueError("sum of source weights must be finite")
    thresholds = spec.get("quality_thresholds", {})
    if not isinstance(thresholds, dict):
        raise ValueError("quality_thresholds must map source IDs to threshold objects")
    normalized_thresholds = {}
    for key, row in thresholds.items():
        try:
            source_id = int(key)
        except (TypeError, ValueError) as exc:
            raise ValueError("quality threshold keys must be source IDs") from exc
        if source_id not in seen or not isinstance(row, dict):
            raise ValueError("quality thresholds must target a selected source")
        clean = {}
        if "min_score" in row:
            score = row["min_score"]
            if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
                raise ValueError("min_score must be finite")
            clean["min_score"] = float(score)
        if "min_int" in row:
            quality_int = row["min_int"]
            if isinstance(quality_int, bool) or not isinstance(quality_int, int) or not 0 <= quality_int <= 254:
                raise ValueError("min_int must be in 0..254; 255 means unknown")
            clean["min_int"] = quality_int
        normalized_thresholds[str(source_id)] = clean
    exclusions = spec.get("exclusions", {})
    if not isinstance(exclusions, dict):
        raise ValueError("exclusions must be an object")
    clean_exclusions = {}
    for key, max_value in (("source_group_ids", 0xFFFFFFFF),
                           ("near_dup_cluster_ids", 0xFFFFFFFFFFFFFFFF)):
        values = exclusions.get(key, [])
        if not isinstance(values, list):
            raise ValueError(f"exclusions.{key} must be an array")
        normalized = []
        for value in values:
            if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= max_value:
                raise ValueError(f"invalid ID in exclusions.{key}")
            normalized.append(value)
        clean_exclusions[key] = sorted(set(normalized))
    hashes = exclusions.get("document_sha256", [])
    if not isinstance(hashes, list) or any(not isinstance(value, str) or len(value) != 64 for value in hashes):
        raise ValueError("document_sha256 exclusions must be hex SHA-256 strings")
    try:
        for value in hashes:
            bytes.fromhex(value)
    except ValueError as exc:
        raise ValueError("invalid document SHA-256 exclusion") from exc
    clean_exclusions["document_sha256"] = sorted(set(value.lower() for value in hashes))
    normalized = {
        "schema": VIEW_SCHEMA,
        "split": split,
        "sources": sorted(sources, key=lambda row: row["source_id"]),
        "quality_thresholds": normalized_thresholds,
        "token_budget": token_budget,
        "seed": seed,
        "persona_marker": spec["persona_marker"],
        "exclusions": clean_exclusions,
    }
    return normalized, split, sources, {int(key): value for key, value in normalized_thresholds.items()}


def _hash_priorities(ordinals: np.ndarray, source_ids: np.ndarray, seed: int) -> np.ndarray:
    """Vectorized SplitMix64 priorities, stable across NumPy versions/platforms."""
    with np.errstate(over="ignore"):
        value = ordinals.astype(np.uint64, copy=False)
        value = value ^ np.uint64(seed)
        value = value ^ (source_ids.astype(np.uint64, copy=False) * np.uint64(0xD6E8FEB86659FD93))
        value = value + np.uint64(0x9E3779B97F4A7C15)
        value = (value ^ (value >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        value = (value ^ (value >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        return value ^ (value >> np.uint64(31))


def _group_exclusion_ids(root: Path, registry: dict[str, Any], wanted: list[int]) -> None:
    rel = Path(registry["path"])
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError("source_groups path must be relative to the corpus root")
    path = root / rel
    if not path.is_file() or path.is_symlink() or _sha256(path) != registry["sha256"]:
        raise ValueError("source-group registry SHA-256 mismatch")
    remaining = set(wanted) - {0}  # ID 0 is the reserved unknown group.
    if not remaining:
        return
    previous_id = 0
    with path.open("r", encoding="utf-8") as stream:
        header = stream.readline().rstrip("\r\n")
        if header != "source_group_id\tgroup_string":
            raise ValueError("source-group registry header is invalid")
        for line in stream:
            raw_id, separator, _group = line.rstrip("\r\n").partition("\t")
            if not separator:
                raise ValueError("source-group registry row is malformed")
            try:
                value = int(raw_id)
            except ValueError as exc:
                raise ValueError("source-group registry contains a non-integer ID") from exc
            if value <= previous_id:
                raise ValueError("source-group IDs must be unique and append-only in registry order")
            previous_id = value
            remaining.discard(value)
    if remaining:
        raise ValueError("view excludes unknown source_group_id values")


def _validate_files(root: Path, manifest: dict[str, Any], paths: dict[str, Path],
                    group_path: Path | None) -> None:
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise ValueError("manifest files must map relative paths to SHA-256 values")
    for key in ("start", "length", "cumulative", "metadata"):
        path = paths[key]
        relative = path.relative_to(root).as_posix()
        entry = files.get(relative, files.get(path.name))
        digest = _manifest_file_sha(files, relative) or _manifest_file_sha(files, path.name)
        if (not isinstance(digest, str) or len(digest) != 64 or _sha256(path) != digest or
                isinstance(entry, dict) and entry.get("bytes") != path.stat().st_size):
            raise ValueError(f"manifest file SHA-256 mismatch: {path.name}")
    if group_path is not None:
        group_rel = group_path.relative_to(root).as_posix()
        entry = files.get(group_rel, files.get(group_path.name))
        digest = (_manifest_file_sha(files, group_rel) or
                  _manifest_file_sha(files, group_path.name))
        if (not isinstance(digest, str) or _sha256(group_path) != digest or
                isinstance(entry, dict) and entry.get("bytes") != group_path.stat().st_size):
            raise ValueError("manifest source-group file SHA-256 mismatch")


def _eligible_rows(metadata: np.ndarray, lengths: np.ndarray, first: int, spec: dict[str, Any],
                   sources: dict[int, dict[str, Any]], shard_registry_ids: np.ndarray,
                   shard_registry_sources: np.ndarray,
                   policies: dict[int, dict[str, Any]], thresholds: dict[int, dict[str, Any]],
                   sha_sidecar: np.memmap | None, sha_exclusions: set[bytes]) -> np.ndarray:
    rows = metadata[first:first + len(lengths)]
    if rows.dtype != METADATA_DTYPE:
        raise ValueError("document metadata dtype does not match the frozen schema")
    if not np.array_equal(rows["token_count"].astype(np.uint64), lengths.astype(np.uint64)):
        raise ValueError("metadata token_count disagrees with int64 span length")
    selected_source_ids = {row["source_id"] for row in spec["sources"]}
    source_ids = rows["source_id"]
    shard_ids = rows["shard_id"]
    policy_ids = rows["policy_screen_version"]
    for source_id in np.unique(source_ids):
        if int(source_id) not in sources:
            raise ValueError("metadata references an unregistered source_id")
    positions = np.searchsorted(shard_registry_ids, shard_ids)
    if (len(shard_registry_ids) == 0 or np.any(positions >= len(shard_registry_ids)) or
            np.any(shard_registry_ids[positions] != shard_ids) or
            np.any(shard_registry_sources[positions] != source_ids)):
        raise ValueError("metadata references an unknown or mismatched shard_id")
    for policy_id in np.unique(policy_ids):
        if int(policy_id) not in policies:
            raise ValueError("metadata references an unregistered policy_screen_version")
    keep = np.isin(source_ids, np.fromiter(selected_source_ids, dtype=np.uint32))
    keep &= (lengths >= 2)
    flags = rows["holdout_flag"]
    keep &= (flags & np.uint8(0b10)) == 0  # Locked-eval bit: mandatory exclusion.
    if spec["split"] == "train":
        keep &= (flags & np.uint8(0b01)) == 0
    else:
        keep &= (flags & np.uint8(0b01)) != 0
    if spec["persona_marker"] == "exclude":
        keep &= (flags & np.uint8(0b100)) == 0
    excluded_groups = spec["exclusions"]["source_group_ids"]
    if excluded_groups:
        keep &= ~np.isin(rows["source_group_id"], np.asarray(excluded_groups, dtype=np.uint32))
    excluded_clusters = spec["exclusions"]["near_dup_cluster_ids"]
    if excluded_clusters:
        keep &= ~np.isin(rows["near_dup_cluster_id"], np.asarray(excluded_clusters, dtype=np.uint64))
    for source in spec["sources"]:
        source_id = source["source_id"]
        source_mask = source_ids == source_id
        keep &= ~source_mask | (policy_ids >= source["min_policy_screen_version"])
        threshold = thresholds.get(source_id, {})
        if "min_score" in threshold:
            score = rows["quality_score"]
            keep &= ~source_mask | (np.isfinite(score) & (score >= threshold["min_score"]))
        if "min_int" in threshold:
            quality_int = rows["quality_int"]
            keep &= ~source_mask | ((quality_int != 255) & (quality_int >= threshold["min_int"]))
    if sha_exclusions:
        if sha_sidecar is None:
            raise ValueError("document SHA exclusions require the optional SHA-256 sidecar")
        raw = sha_sidecar[first:first + len(lengths)]
        excluded = np.asarray([np.frombuffer(value, dtype="V32")[0] for value in sha_exclusions], dtype="V32")
        keep &= ~np.isin(raw, excluded)
    return keep


def _waterfill_quotas(total_tokens: dict[int, int], sources: list[dict[str, Any]], budget: int) -> dict[int, int]:
    active = [row for row in sources if total_tokens[row["source_id"]] > 0]
    quotas = {row["source_id"]: 0 for row in sources}
    remaining = budget
    while active and remaining > 0:
        weight_sum = sum(row["weight"] for row in active)
        clipped = [row for row in active
                   if total_tokens[row["source_id"]] <= remaining * row["weight"] / weight_sum]
        if clipped:
            for row in clipped:
                source_id = row["source_id"]
                amount = total_tokens[source_id]
                quotas[source_id] = amount
                remaining -= amount
            active = [row for row in active if row not in clipped]
            continue
        raw = {row["source_id"]: remaining * row["weight"] / weight_sum for row in active}
        for source_id, amount in raw.items():
            quotas[source_id] = int(math.floor(amount))
        used = sum(quotas[row["source_id"]] for row in active)
        remaining -= used
        for row in sorted(active, key=lambda item: item["source_id"]):
            source_id = row["source_id"]
            if remaining <= 0:
                break
            if quotas[source_id] < total_tokens[source_id]:
                quotas[source_id] += 1
                remaining -= 1
        break
    return quotas


def _write_npy_from_raw(raw_path: Path, final_path: Path, dtype: np.dtype, count: int) -> str:
    temp_path = final_path.with_name(final_path.name + ".tmp")
    with raw_path.open("rb") as source, temp_path.open("wb") as target:
        np.lib.format.write_array_header_1_0(
            target, {"descr": np.lib.format.dtype_to_descr(dtype),
                     "fortran_order": False, "shape": (count,)})
        for block in iter(lambda: source.read(8 << 20), b""):
            target.write(block)
        target.flush()
        os.fsync(target.fileno())
    os.replace(temp_path, final_path)
    return _sha256(final_path)


def build_document_view(root: Path, split: str, family: str, spec: dict[str, Any] | Path,
                        output_dir: Path, chunk_rows: int = CHUNK_ROWS) -> dict[str, Any]:
    """Build a deterministic token-budget view, using bounded chunk memory.

    Source weights define target token shares. Documents are sampled by a
    stable SplitMix64 priority with probability target_tokens/source_eligible_tokens;
    whole documents only are emitted, so actual tokens never exceed the budget.
    A shortest eligible document per source is reserved when it fits the quota,
    keeping small test and pilot views useful. Random sampling can underfill the
    requested budget; exact selected counts are recorded in the receipt.
    """
    root, output_dir = Path(root), Path(output_dir)
    if isinstance(spec, Path):
        try:
            spec_obj = json.loads(spec.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError("invalid view specification JSON") from exc
    else:
        spec_obj = spec
    normalized, spec_split, source_rows, thresholds = _normalize_spec(spec_obj)
    if split != spec_split:
        raise ValueError("function split does not match view specification")
    manifest, _manifest_path, manifest_sha = _load_root(root)
    sources, shards, policies, group_registry = _registry_maps(manifest)
    shard_registry_ids = np.asarray(sorted(shards), dtype=np.uint32)
    shard_registry_sources = np.asarray(
        [shards[int(shard_id)]["source_id"] for shard_id in shard_registry_ids], dtype=np.uint32)
    for row in source_rows:
        if row["source_id"] not in sources:
            raise ValueError("view selects an unregistered source_id")
        minimum = row["min_policy_screen_version"]
        if minimum and minimum not in policies:
            raise ValueError("view policy minimum is not registered")
    _group_exclusion_ids(root, group_registry, normalized["exclusions"]["source_group_ids"])
    paths = _binary_paths(root, split, family)
    mask_prefix = family if (root / f"{family}.bin").is_file() else f"{split}_{family}"
    mask_path = root / f"{mask_prefix}.assistant_mask.bin"
    if mask_path.exists() or mask_path.is_symlink():
        raise ValueError("view builder accepts the mask-free pretrain-only format")
    for key in ("tokens", "start", "length", "cumulative", "metadata"):
        if not paths[key].is_file() or paths[key].is_symlink():
            raise ValueError(f"missing or invalid binary {key} file")
    starts = np.load(paths["start"], mmap_mode="r", allow_pickle=False)
    lengths = np.load(paths["length"], mmap_mode="r", allow_pickle=False)
    cumulative = np.load(paths["cumulative"], mmap_mode="r", allow_pickle=False)
    metadata = np.load(paths["metadata"], mmap_mode="r", allow_pickle=False)
    if (starts.ndim != 1 or lengths.shape != starts.shape or metadata.shape != starts.shape or
            starts.dtype != np.dtype("<i8") or lengths.dtype != np.dtype("<i8") or
            cumulative.shape != starts.shape or cumulative.dtype != np.dtype("<i8") or
            metadata.dtype != METADATA_DTYPE or len(starts) == 0):
        raise ValueError("binary span/metadata geometry or dtype is invalid")
    token_count = paths["tokens"].stat().st_size // 2
    if paths["tokens"].stat().st_size % 2:
        raise ValueError("token file is not uint16 aligned")
    if paths["sha256"].exists() or paths["sha256"].is_symlink():
        if (not paths["sha256"].is_file() or paths["sha256"].is_symlink() or
                paths["sha256"].stat().st_size != len(starts) * 32):
            raise ValueError("document SHA sidecar geometry is invalid")
        sha_sidecar = np.memmap(paths["sha256"], dtype="V32", mode="r", shape=(len(starts),))
    elif normalized["exclusions"]["document_sha256"]:
        raise ValueError("document SHA exclusions require the optional SHA-256 sidecar")
    else:
        sha_sidecar = None
    group_path = root / group_registry["path"]
    _validate_files(root, manifest, paths, group_path)
    sha_exclusions = {bytes.fromhex(value) for value in normalized["exclusions"]["document_sha256"]}
    if sha_exclusions:
        manifest_files = manifest["files"]
        expected_sha_file = (_manifest_file_sha(manifest_files, paths["sha256"].relative_to(root).as_posix()) or
                             _manifest_file_sha(manifest_files, paths["sha256"].name))
        if not isinstance(expected_sha_file, str) or _sha256(paths["sha256"]) != expected_sha_file:
            raise ValueError("manifest document SHA-sidecar hash mismatch")

    # Validate the entire span order and gather eligible token mass and a small
    # fallback candidate per source without constructing document objects.
    source_ids = [row["source_id"] for row in source_rows]
    token_mass = {source_id: 0 for source_id in source_ids}
    shortest: dict[int, tuple[int, int, int]] = {}
    expected_start = 0
    expected_samples = 0
    locked_eval_hit_count = 0
    observed_locked_eval_counts = {"train": 0, "val": 0}
    hit_ordinals = _locked_eval_ordinals(root, manifest, len(starts))
    if len(hit_ordinals) and (int(hit_ordinals[0]) < 0 or int(hit_ordinals[-1]) >= len(starts)):
        raise ValueError("locked-eval sidecar ordinal is outside the document index")
    hit_cursor = 0
    seed = normalized["seed"]
    for first in range(0, len(starts), chunk_rows):
        end = min(len(starts), first + chunk_rows)
        start_block = starts[first:end]
        length_block = lengths[first:end]
        if (np.any(length_block <= 0) or int(start_block[0]) != expected_start or
                (len(start_block) > 1 and not np.array_equal(
                    start_block[1:], expected_start + np.cumsum(length_block[:-1], dtype=np.int64)))):
            raise ValueError("binary document span boundaries are corrupt or out of order")
        expected_start = int(start_block[-1]) + int(length_block[-1])
        sample_counts = np.maximum(length_block - 1, 0)
        expected_prefix = expected_samples + np.cumsum(sample_counts, dtype=np.int64)
        if not np.array_equal(cumulative[first:end], expected_prefix):
            raise ValueError("root cumulative sample-start index disagrees with spans")
        expected_samples = int(expected_prefix[-1])
        keep = _eligible_rows(metadata, length_block, first, normalized, sources,
                              shard_registry_ids, shard_registry_sources,
                              policies, thresholds, sha_sidecar, sha_exclusions)
        rows = metadata[first:end]
        locked_hits = (rows["holdout_flag"] & np.uint8(0b10)) != 0
        val_hits = (rows["holdout_flag"] & np.uint8(0b01)) != 0
        flagged_ordinals = first + np.flatnonzero(locked_hits)
        expected_hit_block = hit_ordinals[hit_cursor:hit_cursor + len(flagged_ordinals)]
        if not np.array_equal(flagged_ordinals, expected_hit_block):
            raise ValueError("locked-eval hit ordinals disagree with metadata holdout bits")
        hit_cursor += len(flagged_ordinals)
        observed_locked_eval_counts["train"] += int(np.count_nonzero(locked_hits & ~val_hits))
        observed_locked_eval_counts["val"] += int(np.count_nonzero(locked_hits & val_hits))
        locked_eval_hit_count = observed_locked_eval_counts[split]
        ordinals = np.arange(first, end, dtype=np.uint64)
        priorities = _hash_priorities(ordinals, rows["source_id"], seed)
        for source_id in source_ids:
            take = keep & (rows["source_id"] == source_id)
            if not np.any(take):
                continue
            token_mass[source_id] += int(np.sum(rows["token_count"][take], dtype=np.uint64))
            local = np.flatnonzero(take)
            local_counts = rows["token_count"][local]
            local_min = np.min(local_counts)
            min_rows = local[local_counts == local_min]
            offset = int(min_rows[int(np.argmin(priorities[min_rows]))])
            candidate = (int(rows["token_count"][offset]), int(priorities[offset]), first + offset)
            if source_id not in shortest or candidate < shortest[source_id]:
                shortest[source_id] = candidate
    if expected_start != token_count:
        raise ValueError("binary document spans do not cover the token file")
    contract = manifest["locked_eval"]
    if observed_locked_eval_counts != contract["split_hit_counts"]:
        raise ValueError("locked-eval manifest counts disagree with metadata holdout bits")
    if sum(observed_locked_eval_counts.values()) != contract["total_hit_count"]:
        raise ValueError("locked-eval total count disagrees with metadata holdout bits")
    if hit_cursor != len(hit_ordinals):
        raise ValueError("locked-eval hit sidecar contains unflagged documents")
    quotas = _waterfill_quotas(token_mass, source_rows, normalized["token_budget"])
    fallback_rows = {}
    for source_id in source_ids:
        candidate = shortest.get(source_id)
        if candidate and candidate[0] <= quotas[source_id] and quotas[source_id] > 0:
            fallback_rows[source_id] = candidate[2]
    thresholds64 = {}
    reserved_tokens = {source_id: 0 for source_id in source_ids}
    for source_id in source_ids:
        total = token_mass[source_id]
        quota = quotas[source_id]
        if total <= 0 or quota <= 0:
            thresholds64[source_id] = 0
        elif quota >= total:
            thresholds64[source_id] = 1 << 64
        else:
            thresholds64[source_id] = int((quota / total) * (1 << 64))
        if source_id in fallback_rows:
            reserved_tokens[source_id] = shortest[source_id][0]

    output_dir.mkdir(parents=True, exist_ok=True)
    if output_dir.is_symlink():
        raise ValueError("view output directory may not be a symlink")
    prefix = f"{split}_{family}.view"
    raw_index = output_dir / f".{prefix}.ordinals.raw"
    raw_cumulative = output_dir / f".{prefix}.cumulative.raw"
    index_path = output_dir / f"{prefix}_doc_ordinals.npy"
    cumulative_path = output_dir / f"{prefix}_cumulative_starts.npy"
    receipt_path = output_dir / f"{prefix}_receipt.json"
    selected_docs = {source_id: 0 for source_id in source_ids}
    selected_tokens = {source_id: 0 for source_id in source_ids}
    remaining = {source_id: quotas[source_id] - reserved_tokens[source_id]
                 for source_id in source_ids}
    total_starts = 0
    try:
        with raw_index.open("wb") as index_stream, raw_cumulative.open("wb") as cumulative_stream:
            for first in range(0, len(starts), chunk_rows):
                end = min(len(starts), first + chunk_rows)
                rows = metadata[first:end]
                length_block = lengths[first:end]
                keep = _eligible_rows(metadata, length_block, first, normalized, sources,
                                      shard_registry_ids, shard_registry_sources,
                                      policies, thresholds, sha_sidecar, sha_exclusions)
                ordinals = np.arange(first, end, dtype=np.uint64)
                priorities = _hash_priorities(ordinals, rows["source_id"], seed)
                select = np.zeros(end - first, dtype=bool)
                for source_id in source_ids:
                    source_mask = keep & (rows["source_id"] == source_id)
                    if not np.any(source_mask):
                        continue
                    priority_threshold = thresholds64[source_id]
                    fallback = fallback_rows.get(source_id)
                    if priority_threshold == 1 << 64:
                        candidates = source_mask.copy()
                    elif priority_threshold > 0:
                        candidates = source_mask & (priorities < np.uint64(priority_threshold))
                    else:
                        candidates = np.zeros(end - first, dtype=bool)
                    if fallback is not None and first <= fallback < end:
                        candidates[fallback - first] = False
                        select[fallback - first] = True
                    offsets = np.flatnonzero(candidates)
                    if len(offsets) and remaining[source_id] > 0:
                        counts = rows["token_count"][offsets].astype(np.uint64)
                        prefix = np.cumsum(counts, dtype=np.uint64)
                        fits = prefix <= remaining[source_id]
                        if np.any(~fits):
                            fits[np.flatnonzero(~fits)[0]:] = False
                        select[offsets[fits]] = True
                    remaining[source_id] -= int(np.sum(rows["token_count"][select & (rows["source_id"] == source_id)],
                                                        dtype=np.uint64))
                    if fallback is not None and first <= fallback < end and select[fallback - first]:
                        remaining[source_id] += int(rows["token_count"][fallback - first])
                offsets = np.flatnonzero(select)
                if len(offsets):
                    chosen = rows[offsets]
                    chosen_counts = chosen["token_count"].astype(np.int64)
                    chosen_sources = chosen["source_id"]
                    for source_id in source_ids:
                        source_chosen = chosen_sources == source_id
                        if np.any(source_chosen):
                            selected_docs[source_id] += int(np.count_nonzero(source_chosen))
                            selected_tokens[source_id] += int(np.sum(chosen_counts[source_chosen], dtype=np.uint64))
                    (first + offsets).astype("<i8", copy=False).tofile(index_stream)
                    starts_block = total_starts + np.cumsum(chosen_counts - 1, dtype=np.int64)
                    starts_block.astype("<i8", copy=False).tofile(cumulative_stream)
                    total_starts = int(starts_block[-1])
            index_stream.flush()
            cumulative_stream.flush()
            os.fsync(index_stream.fileno())
            os.fsync(cumulative_stream.fileno())
        doc_count = sum(selected_docs.values())
        if doc_count == 0:
            raise ValueError("view filters and token budget selected no documents")
        index_sha = _write_npy_from_raw(raw_index, index_path, np.dtype("<i8"), doc_count)
        cumulative_sha = _write_npy_from_raw(raw_cumulative, cumulative_path,
                                             np.dtype("<i8"), doc_count)
    finally:
        raw_index.unlink(missing_ok=True)
        raw_cumulative.unlink(missing_ok=True)
    spec_sha = hashlib.sha256(_canonical_json(normalized)).hexdigest()
    receipt = {
        "schema": VIEW_RECEIPT_SCHEMA,
        "algorithm": VIEW_ALGORITHM,
        "root_manifest_sha256": manifest_sha,
        "split": split,
        "family": family,
        "spec_sha256": spec_sha,
        "spec_sha256_kind": "canonical-json-v1",
        "index_path": index_path.name,
        "index_sha256": index_sha,
        "index_dtype": "little-endian int64 global document ordinal",
        "index_count": doc_count,
        "cumulative_starts_path": cumulative_path.name,
        "cumulative_starts_sha256": cumulative_sha,
        "document_count": doc_count,
        "token_budget": normalized["token_budget"],
        "selected_token_count": sum(selected_tokens.values()),
        "selected_sample_start_count": total_starts,
        "locked_eval_hit_count": locked_eval_hit_count,
        "persona_marker": normalized["persona_marker"],
        "selected_documents_by_source": {str(key): selected_docs[key] for key in sorted(selected_docs)},
        "selected_tokens_by_source": {str(key): selected_tokens[key] for key in sorted(selected_tokens)},
        "target_tokens_by_source": {str(key): quotas[key] for key in sorted(quotas)},
        "selection_order": "ascending global document ordinal",
        "whole_documents_only": True,
        "holdout_bits": {"bit0": "train excludes; val selects", "bit1": "always excludes",
                         "bit2": "persona_marker controlled by spec"},
    }
    temp_receipt = receipt_path.with_name(receipt_path.name + ".tmp")
    with temp_receipt.open("wb") as stream:
        stream.write(_canonical_json(receipt))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp_receipt, receipt_path)
    return {"index": index_path, "cumulative_starts": cumulative_path,
            "receipt": receipt_path, **receipt}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val"), required=True)
    parser.add_argument("--family", required=True)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    result = build_document_view(args.root, args.split, args.family, args.spec, args.output_dir)
    print(json.dumps({key: str(value) if isinstance(value, Path) else value
                      for key, value in result.items()}, sort_keys=True, indent=2))
