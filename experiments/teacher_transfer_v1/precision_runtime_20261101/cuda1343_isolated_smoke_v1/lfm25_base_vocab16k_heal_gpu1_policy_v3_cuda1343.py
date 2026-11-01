#!/usr/bin/env python3
"""Create a tied-row 16K LFM2.5 Base transplant from a pinned HF checkpoint.

This runner is intentionally separate from the SCO-267 tokenizer builder. It
validates SCO-267's package, verifies the pinned SCO-139 source model, copies
the source rows selected by the row map, proves the copied-token forward path,
and writes a create-only checkpoint plus a hash manifest. It does not train.
The optional CUDA path refuses raw read-only captures and requires a fresh,
versioned WRX admitted-launch receipt issued after the current atomic lease.
The gate checks its supervisor-pinned digest, capture and lease bindings, and
freshness again immediately before model-weight loading.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence


SOURCE_MODEL_ID = "LiquidAI/LFM2.5-8B-A1B-Base"
SOURCE_REVISION = "6cfb83b04b0f0f12a64cb38ab553275d3ffe95d8"
SOURCE_WEIGHTS_SHA256 = "9a57e48f4f70c56d4a2c7718de5cd89bee5c0402ee74b4e5da3ec519192b5c77"
SOURCE_CONFIG_SHA256 = "95073c73f8c3e2ff746a562cf5953059859db53620ebfe6f575430f6567e5aa3"
TARGET_VOCAB_SIZE = 16_384
LABEL = "UNCLEAN"
WRX_ADMITTED_RECEIPT_SCHEMA = "tensor64-wrx-admitted-launch-v1"
WRX_POLICY_SHA256 = "ccdc3c8837a2414bb3498795bd47cb4a72b9c7429744a6e27abb4b06375c6105"
WRX_EVENT_EXCLUSION_IDS = [1284608, 1284691, 1284957]
WRX_EVENT_EXCLUSION_AUTHORITY = "3b98c8d6-6f2b-41ed-aaab-4c84de4db8a6"
RESIDUALS = [
    "178 train-role and 4 validation-role historical HMAC hits remain in the legacy residual ledger.",
    "297 train-role and 2 selection-role lexical candidates remain excluded by the current sidecar.",
    "No complete semantic, source-family, or all-turn SFT contamination audit is claimed.",
    "The lockbox role is excluded from construction, training, scoring, and validation.",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def json_file(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def validate_row_map(row_map: dict[str, Any], source_vocab: int,
                     target_vocab: int) -> list[dict[str, Any]]:
    if row_map.get("schema") != "tensor64-lfm25-tied-row-map-v1":
        raise ValueError("unsupported row-map schema")
    if row_map.get("source_rows") != source_vocab or row_map.get("target_rows") != target_vocab:
        raise ValueError("row-map vocabulary dimensions differ from the configs")
    rows = row_map.get("rows")
    if not isinstance(rows, list) or len(rows) != target_vocab:
        raise ValueError("row map must contain one row plan per target token")
    seen: set[int] = set()
    for entry in rows:
        if not isinstance(entry, dict):
            raise ValueError("row-map entry must be an object")
        target_id = entry.get("target_id")
        source_ids = entry.get("source_row_ids")
        weights = entry.get("weights")
        if type(target_id) is not int or not 0 <= target_id < target_vocab or target_id in seen:
            raise ValueError("target row ids must be unique and in range")
        seen.add(target_id)
        if (not isinstance(source_ids, list) or not source_ids or
                not isinstance(weights, list) or len(source_ids) != len(weights)):
            raise ValueError(f"invalid source decomposition for target row {target_id}")
        if any(type(i) is not int or i < 0 or i >= source_vocab for i in source_ids):
            raise ValueError(f"source row id out of range for target row {target_id}")
        if any(not isinstance(w, (int, float)) or not math.isfinite(w) or w < 0 for w in weights):
            raise ValueError(f"invalid initializer weight for target row {target_id}")
        if not math.isclose(sum(weights), 1.0, rel_tol=1e-6, abs_tol=1e-6):
            raise ValueError(f"initializer weights do not sum to one for target row {target_id}")
    if seen != set(range(target_vocab)):
        raise ValueError("row map does not cover the target vocabulary")
    counts = row_map.get("counts", {})
    if counts.get("exact") + counts.get("mean_of_source_pieces") != target_vocab:
        raise ValueError("row-map summary counts do not cover target rows")
    return rows


def validate_package(package_root: Path, source_model_dir: Path | None = None,
                     source_config_path: Path | None = None) -> dict[str, Any]:
    """Hash- and architecture-check SCO-267 artifacts against the SCO-139 Base."""
    manifest_path = package_root / "manifest_8b.json"
    manifest = json_file(manifest_path)
    if manifest.get("label") != LABEL:
        raise ValueError("the upstream package must retain its UNCLEAN label")
    if not str(manifest.get("checkpoint_status", "")).startswith("NOT_TRAINED"):
        raise ValueError("unexpected upstream checkpoint status")
    model_meta = manifest["model"]
    if model_meta.get("model_id") != SOURCE_MODEL_ID:
        raise ValueError("unexpected model identity")
    if model_meta.get("source_config_sha256") != SOURCE_CONFIG_SHA256:
        raise ValueError("row-map package source config hash differs from the pinned Base")
    expected_source_tokenizer_sha = "c4687c0046da6579aba6f9aa713e9bed61e5fd210b0e012028ae57751d028689"
    if (model_meta.get("source_tokenizer_sha256") != expected_source_tokenizer_sha or
            manifest.get("tokenizer", {}).get("source_tokenizer_sha256") != expected_source_tokenizer_sha):
        raise ValueError("row-map source tokenizer differs from the verified SCO-139 tokenizer")

    config_path = source_config_path or (source_model_dir / "config.json" if source_model_dir else None)
    if config_path is None:
        raise ValueError("provide --source-model-dir or a verified --source-config snapshot")
    source_config_sha = sha256_file(config_path)
    if source_config_sha != SOURCE_CONFIG_SHA256:
        raise ValueError("source config hash differs from SCO-139's verified Base")
    source_config = json_file(config_path)
    if source_model_dir is not None:
        source_tokenizer_path = source_model_dir / "tokenizer.json"
        if not source_tokenizer_path.is_file() or sha256_file(source_tokenizer_path) != expected_source_tokenizer_sha:
            raise ValueError("loaded source directory tokenizer differs from the verified SCO-139 tokenizer")
    expected_source = {
        "model_type": "lfm2_moe", "vocab_size": 128_000, "hidden_size": 2048,
        "tie_word_embeddings": True, "bos_token_id": 124894,
        "eos_token_id": 124900, "pad_token_id": 124893,
        "num_hidden_layers": 24, "num_experts": 32,
    }
    for key, expected in expected_source.items():
        if source_config.get(key) != expected:
            raise ValueError(f"pinned source config has unexpected {key}")

    config_path_target = package_root / "config_8b.json"
    tokenizer_config_path = package_root / "tokenizer_config_8b.json"
    row_map_path = package_root / "tied_embedding_row_map.json"
    tokenizer_path = package_root / "lfm25_base_globalmass16k.tokenizer.json"
    expected_files = {
        config_path_target: manifest["target_artifacts"]["config_sha256"],
        tokenizer_config_path: manifest["target_artifacts"]["tokenizer_config_sha256"],
        row_map_path: manifest["row_map"]["sha256"],
        tokenizer_path: manifest["tokenizer"]["target_tokenizer_sha256"],
    }
    for path, expected in expected_files.items():
        if sha256_file(path) != expected:
            raise ValueError(f"artifact hash mismatch: {path.name}")
    target_config = json_file(config_path_target)
    tokenizer_config = json_file(tokenizer_config_path)
    for key, expected in {
        "model_type": "lfm2_moe", "vocab_size": TARGET_VOCAB_SIZE,
        "hidden_size": 2048, "tie_word_embeddings": True,
        "bos_token_id": 16373, "eos_token_id": 16378, "pad_token_id": 1,
        "num_hidden_layers": source_config["num_hidden_layers"],
        "num_experts": source_config["num_experts"],
    }.items():
        if target_config.get(key) != expected:
            raise ValueError(f"target config has unexpected {key}")
    allowed_config_changes = {"vocab_size", "pad_token_id", "bos_token_id", "eos_token_id"}
    for key in source_config.keys() | target_config.keys():
        if key not in allowed_config_changes and source_config.get(key) != target_config.get(key):
            raise ValueError(f"target config changed source architecture field {key}")
    if (target_config.get("layer_types") != source_config.get("layer_types") or
            target_config.get("conv_L_cache") != source_config.get("conv_L_cache") or
            target_config.get("moe_intermediate_size") != source_config.get("moe_intermediate_size")):
        raise ValueError("target config changed LFM convolution/MoE architecture fields")
    if target_config.get("bos_token_id") >= TARGET_VOCAB_SIZE or target_config.get("eos_token_id") >= TARGET_VOCAB_SIZE:
        raise ValueError("source special ids leaked into the resized config")
    if tokenizer_config.get("bos_token") != "<|startoftext|>" or tokenizer_config.get("eos_token") != "<|im_end|>" or tokenizer_config.get("pad_token") != "<|pad|>":
        raise ValueError("target tokenizer special-token spellings differ from the selected config")

    row_map = json_file(row_map_path)
    rows = validate_row_map(row_map, source_config["vocab_size"], TARGET_VOCAB_SIZE)
    tokenizer_data = json_file(tokenizer_path)
    effective = dict(tokenizer_data.get("model", {}).get("vocab", {}))
    for added in tokenizer_data.get("added_tokens", []):
        token, token_id = added.get("content"), added.get("id")
        if not isinstance(token, str) or type(token_id) is not int:
            raise ValueError("malformed target AddedToken entry")
        if token in effective and effective[token] != token_id:
            raise ValueError("target AddedToken id differs from its vocabulary row")
        effective[token] = token_id
    effective_ids = list(effective.values())
    if len(effective) != TARGET_VOCAB_SIZE or set(effective_ids) != set(range(TARGET_VOCAB_SIZE)):
        raise ValueError("target tokenizer is not exactly 16,384 contiguous effective ids")
    if len(tokenizer_data.get("added_tokens", [])) != 124:
        raise ValueError("target tokenizer did not preserve all 124 LFM AddedTokens")
    if row_map["counts"].get("exact") != TARGET_VOCAB_SIZE or row_map["counts"].get("mean_of_source_pieces") != 0:
        raise ValueError("SCO-267 target rows are expected to be exact source-row copies")
    return {
        "manifest_path": manifest_path,
        "manifest_sha256": sha256_file(manifest_path),
        "source_model_id": SOURCE_MODEL_ID,
        "source_revision": SOURCE_REVISION,
        "row_map_build_revision": model_meta.get("repo_revision"),
        "revision_compatibility_basis": "The package revision label differs; pinned source config and tokenizer hashes are byte-identical to SCO-139, so row identities remain exact.",
        "source_config": source_config,
        "source_config_sha256": source_config_sha,
        "source_weights_path": source_model_dir / "model.safetensors" if source_model_dir else None,
        "target_config": target_config,
        "target_config_sha256": sha256_file(config_path_target),
        "tokenizer_config": tokenizer_config,
        "tokenizer_config_sha256": sha256_file(tokenizer_config_path),
        "tokenizer_path": tokenizer_path,
        "tokenizer_sha256": sha256_file(tokenizer_path),
        "row_map": row_map,
        "row_map_rows": rows,
        "row_map_sha256": sha256_file(row_map_path),
    }


def initialize_rows(source_weight: Any, rows: Sequence[dict[str, Any]]) -> Any:
    """Initialize target rows by the pinned weighted source-row decomposition."""
    if hasattr(source_weight, "index_select") and source_weight.__class__.__module__.startswith("torch"):
        import torch
        target = torch.empty((len(rows), source_weight.shape[1]), dtype=source_weight.dtype,
                             device=source_weight.device)
        with torch.no_grad():
            for entry in rows:
                ids = torch.tensor(entry["source_row_ids"], dtype=torch.long, device=source_weight.device)
                weights = torch.tensor(entry["weights"], dtype=source_weight.dtype, device=source_weight.device)
                target[entry["target_id"]].copy_((source_weight.index_select(0, ids) * weights[:, None]).sum(0))
        return target
    # A small pure-Python path is used by CPU fixtures and keeps import-time
    # dependencies empty; production tensors take the torch branch above.
    width = len(source_weight[0])
    target = [[0.0 for _ in range(width)] for _ in rows]
    for entry in rows:
        tid = entry["target_id"]
        for sid, weight in zip(entry["source_row_ids"], entry["weights"]):
            for col in range(width):
                target[tid][col] += float(source_weight[sid][col]) * float(weight)
    return target


def target_to_source_ids(target_ids: Iterable[int], rows: Sequence[dict[str, Any]]) -> list[int]:
    """Map a target sequence to source ids when every piece has one exact row."""
    result: list[int] = []
    for target_id in target_ids:
        if type(target_id) is not int or target_id < 0 or target_id >= len(rows):
            raise ValueError(f"target token id outside resized vocabulary: {target_id}")
        entry = rows[target_id]
        if entry.get("kind") != "exact" or len(entry["source_row_ids"]) != 1 or entry["weights"] != [1.0]:
            raise ValueError(f"target id {target_id} has no one-to-one source-token mapping")
        result.append(entry["source_row_ids"][0])
    return result


def reencode_ids(source_ids: Sequence[int], source_tokenizer: Any, target_tokenizer: Any) -> list[int]:
    """Decode source ids and encode with target tokenizer, retaining special text."""
    text = source_tokenizer.decode(list(source_ids), skip_special_tokens=False)
    return list(target_tokenizer.encode(text, add_special_tokens=False))


def apply_tied_weight_table(model: Any, target_weight: Any, target_config: dict[str, Any],
                            embedding_factory: Callable[[Any, int], Any]) -> None:
    """Replace only the input/output vocabulary matrix and enforce HF tying."""
    old_input = model.get_input_embeddings()
    old_output = model.get_output_embeddings()
    if old_input is None or old_output is None or not hasattr(old_output, "weight"):
        raise ValueError("model does not expose LFM input and output embeddings")
    if not getattr(model.config, "tie_word_embeddings", False):
        raise ValueError("source model is not configured for tied embeddings")
    new_input = embedding_factory(target_weight, int(target_config["pad_token_id"]))
    model.set_input_embeddings(new_input)
    for key in ("vocab_size", "bos_token_id", "eos_token_id", "pad_token_id"):
        setattr(model.config, key, int(target_config[key]))
    if getattr(model, "generation_config", None) is not None:
        for key in ("bos_token_id", "eos_token_id", "pad_token_id"):
            setattr(model.generation_config, key, int(target_config[key]))
    tie = getattr(model, "tie_weights", None)
    if not callable(tie):
        raise ValueError("model has no tie_weights() implementation")
    tie()
    new_output = model.get_output_embeddings()
    if new_output.weight is not new_input.weight:
        # Transformers LFM wrappers expose a Linear lm_head. Rebind its
        # Parameter to the new embedding storage, retaining the output module.
        new_output.weight = new_input.weight
    if new_input.weight is not new_output.weight:
        raise ValueError("input embedding and output head are not tied after resizing")
    weight_shape = getattr(new_input.weight, "shape", None)
    if weight_shape is None:
        weight_shape = (len(new_input.weight), len(new_input.weight[0]))
    shape = tuple(int(x) for x in weight_shape)
    if shape != (int(target_config["vocab_size"]), int(target_config["hidden_size"])):
        raise ValueError(f"resized tied weight has unexpected shape {shape}")


def _parse_utc(value: Any, name: str) -> datetime:
    if not isinstance(value, str):
        raise ValueError(f"admitted receipt has no {name}")
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError(f"{name} must include a UTC offset")
    return parsed.astimezone(timezone.utc)


def _require_sha256(value: Any, name: str) -> str:
    if (not isinstance(value, str) or len(value) != 64 or
            any(ch not in "0123456789abcdefABCDEF" for ch in value)):
        raise ValueError(f"admitted receipt has no valid {name}")
    return value.lower()


def verify_cuda_gate(admitted_receipt_path: Path | None,
                     admitted_receipt_sha: str | None,
                     device: str, now: datetime | None = None, *,
                     expected_issue_id: str = "SCO-266") -> dict[str, Any]:
    if expected_issue_id not in ("SCO-266", "SCO-301"):
        raise ValueError("CUDA gate refuses unrecognized Paperclip issue scope")
    if not device.startswith("cuda"):
        raise ValueError("the real model transplant requires an explicitly admitted CUDA device")
    if device != "cuda:0":
        raise ValueError("UUID-pinned launch requires the single visible device cuda:0")
    if not admitted_receipt_path or not admitted_receipt_sha:
        raise ValueError("CUDA launch requires a versioned admitted receipt and digest")
    receipt_path = Path(admitted_receipt_path)
    if receipt_path.is_symlink() or not receipt_path.is_file():
        raise ValueError("admitted receipt must be a regular, non-symlink file")
    expected_path = os.environ.get("T64_WRX_ADMITTED_RECEIPT_PATH", "")
    if not expected_path or Path(expected_path).resolve() != receipt_path.resolve():
        raise ValueError("admitted receipt path was not supplied by the launch supervisor")
    raw_receipt = receipt_path.read_bytes()
    actual_receipt_sha = hashlib.sha256(raw_receipt).hexdigest()
    expected_receipt_sha = _require_sha256(admitted_receipt_sha, "receipt SHA-256")
    supervisor_receipt_sha = _require_sha256(
        os.environ.get("T64_WRX_ADMITTED_RECEIPT_SHA256"), "supervisor-pinned receipt SHA-256")
    if actual_receipt_sha != expected_receipt_sha or actual_receipt_sha != supervisor_receipt_sha:
        raise ValueError("admitted receipt digest does not match the supervisor-pinned hash")
    try:
        receipt = json.loads(raw_receipt.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("admitted receipt is not valid UTF-8 JSON") from exc
    if not isinstance(receipt, dict):
        raise ValueError("admitted receipt must be a JSON object")
    if receipt.get("schema") != WRX_ADMITTED_RECEIPT_SCHEMA or receipt.get("schema_version") != 1:
        raise ValueError("unsupported or unversioned WRX admitted receipt")
    if receipt.get("decision") != "admitted" or receipt.get("issue_id") != expected_issue_id:
        raise ValueError(f"receipt is not an admitted {expected_issue_id} launch")
    if receipt.get("evidence") != "HOST" or receipt.get("label") != "UNCLEAN":
        raise ValueError("receipt evidence label must be HOST / UNCLEAN")
    if receipt.get("lease_acquired") is not True:
        raise ValueError("admitted receipt does not attest an acquired atomic lease")

    timestamp = receipt.get("captured_utc")
    captured = _parse_utc(timestamp, "captured_utc")
    current = now or datetime.now(timezone.utc)
    age = (current - captured.astimezone(timezone.utc)).total_seconds()
    if age < -60 or age > 300:
        raise ValueError(f"WRX admission is not fresh (age {age:.1f}s; maximum is 300s)")
    lease_acquired = _parse_utc(receipt.get("lease_acquired_utc"), "lease_acquired_utc")
    receipt_issued = _parse_utc(receipt.get("receipt_issued_utc"), "receipt_issued_utc")
    if lease_acquired < captured or receipt_issued < lease_acquired or receipt_issued > current + timedelta(seconds=60):
        raise ValueError("admitted receipt timestamps are not ordered around the lease acquisition")
    if (current - receipt_issued).total_seconds() > 300:
        raise ValueError("admitted receipt was issued outside the 300-second freshness window")

    gpu_index = receipt.get("gpu_index")
    if gpu_index != 1:
        raise ValueError("SCO-301 dedicated GPU1 cofit verifier refuses other GPUs")
    gpu_uuid = receipt.get("gpu_id")
    if type(gpu_index) is not int or gpu_index < 0:
        raise ValueError("admitted receipt has no valid gpu_index")
    if not isinstance(gpu_uuid, str) or not gpu_uuid.strip():
        raise ValueError("admitted receipt has no physical gpu_id")
    gpu_uuid = gpu_uuid.strip()
    if not isinstance(receipt.get("lease_id"), str) or not receipt["lease_id"].strip():
        raise ValueError("admitted receipt has no lease_id")
    lease_id = receipt["lease_id"].strip()
    if not lease_id.startswith(f"{expected_issue_id}-"):
        raise ValueError(f"admitted receipt lease_id is not scoped to {expected_issue_id}")
    if receipt.get("policy_sha256") != WRX_POLICY_SHA256:
        raise ValueError("admitted receipt WRX policy hash differs from the reconciled pin")
    if receipt.get("event_record_exclusion_authority") != WRX_EVENT_EXCLUSION_AUTHORITY:
        raise ValueError("admitted receipt lacks the current exact-record disposition authority")
    if receipt.get("event_record_exclusions") != WRX_EVENT_EXCLUSION_IDS:
        raise ValueError("admitted receipt event exclusions differ from the exact approved list")
    if receipt.get("other_fatal_event_count") != 0:
        raise ValueError("admitted receipt reports other fatal driver or hardware events")
    for field in ("admission_capture_sha256", "supervisor_sha256", "spec_sha256", "lease_row_sha256"):
        _require_sha256(receipt.get(field), field)

    capture_path_value = receipt.get("admission_capture_path")
    if not isinstance(capture_path_value, str) or not capture_path_value:
        raise ValueError("admitted receipt has no read-only admission capture path")
    capture_path = Path(capture_path_value)
    if capture_path.is_symlink() or not capture_path.is_file():
        raise ValueError("admission capture must be a regular, non-symlink file")
    capture_bytes = capture_path.read_bytes()
    capture_sha = hashlib.sha256(capture_bytes).hexdigest()
    if capture_sha != receipt["admission_capture_sha256"].lower():
        raise ValueError("read-only admission capture hash differs from the admitted receipt")
    try:
        capture = json.loads(capture_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("admission capture is not valid UTF-8 JSON") from exc
    if not isinstance(capture, dict):
        raise ValueError("admission capture must be a JSON object")
    scope = capture.get("scope")
    capture_gpu_index = scope.get("gpuIndex") if isinstance(scope, dict) else None
    capture_gpu_uuid = (scope.get("gpuUuid") if isinstance(scope, dict) else None) or capture.get("gpuUuid")
    if capture.get("capturedAtUtc") != timestamp:
        raise ValueError("admitted receipt timestamp differs from its read-only capture")
    if capture_gpu_index != gpu_index or str(capture_gpu_uuid).casefold() != gpu_uuid.casefold():
        raise ValueError("admitted receipt GPU scope differs from the read-only capture")
    if capture.get("policySha256") != WRX_POLICY_SHA256:
        raise ValueError("read-only admission capture has a different WRX policy hash")
    if capture.get("eventRecordExclusions") != WRX_EVENT_EXCLUSION_IDS:
        raise ValueError("read-only admission capture does not carry the exact event exclusion list")
    capture_events = capture.get("events")
    if (not isinstance(capture_events, dict) or capture_events.get("querySucceeded") is not True
            or capture_events.get("otherCount") != 0):
        raise ValueError("read-only admission capture does not prove a successful zero-other-event query")

    expected_supervisor = _require_sha256(
        os.environ.get("T64_WRX_EXPECTED_SUPERVISOR_SHA256"), "expected supervisor SHA-256")
    expected_spec = _require_sha256(
        os.environ.get("T64_WRX_EXPECTED_SPEC_SHA256"), "expected sequence spec SHA-256")
    if receipt["supervisor_sha256"].lower() != expected_supervisor:
        raise ValueError("admitted receipt supervisor hash differs from the pinned launch supervisor")
    if receipt["spec_sha256"].lower() != expected_spec:
        raise ValueError("admitted receipt sequence spec hash differs from the pinned launch spec")

    # Pin the process to one admitted physical card by UUID. In this mode the
    # launcher's logical cuda:0 is unambiguous and cannot silently select the
    # other card when Windows enumeration changes.
    visible_uuid = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if visible_uuid.casefold() != gpu_uuid.casefold():
        raise ValueError("CUDA_VISIBLE_DEVICES must contain only the admitted gpuUuid")

    canonical_lease_path = os.environ.get("T64_WRX_CANONICAL_LEASE_PATH", "")
    if not canonical_lease_path:
        raise ValueError("launch supervisor did not provide the canonical lease path")
    lease_path = Path(canonical_lease_path)
    lease_bytes = lease_path.read_bytes()
    lease_text = lease_bytes.decode("utf-8-sig")
    lease_rows = [line for line in lease_text.splitlines()
                  if line.split("\t", 1)[0] == str(gpu_index)]
    if len(lease_rows) != 1:
        raise ValueError("canonical lease has a missing or duplicate row for the admitted GPU")
    lease_fields = lease_rows[0].split("\t")
    if len(lease_fields) < 4 or lease_fields[1] != lease_id:
        raise ValueError(f"current canonical lease no longer belongs to the admitted {expected_issue_id} run")
    if _parse_utc(lease_fields[3], "canonical lease acquisition timestamp") != lease_acquired:
        raise ValueError("canonical lease acquisition timestamp differs from the admitted receipt")
    current_lease_row_sha = hashlib.sha256(lease_rows[0].encode("utf-8")).hexdigest()
    if current_lease_row_sha != receipt["lease_row_sha256"].lower():
        raise ValueError("current canonical lease row hash differs from the admitted receipt")

    parent_pid = os.environ.get("T64_WRX_SUPERVISOR_PID", "")
    if not parent_pid.isdigit() or int(parent_pid) != os.getppid():
        raise ValueError("model process is not a direct child of the admitted launch supervisor")
    return {"admitted_receipt_sha256": actual_receipt_sha,
            "admission_capture_sha256": receipt["admission_capture_sha256"].lower(),
            "supervisor_sha256": expected_supervisor, "spec_sha256": expected_spec,
            "admission_utc": timestamp, "lease_id": lease_id,
            "gpu_index": gpu_index, "gpu_uuid": gpu_uuid, "device": device}


def _verify_source_weights(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.stat().st_size != 16_936_006_912:
        raise ValueError("pinned SCO-139 model.safetensors byte length differs")
    actual = sha256_file(path)
    if actual != SOURCE_WEIGHTS_SHA256:
        raise ValueError(f"pinned SCO-139 model.safetensors SHA-256 mismatch: {actual}")


def _hash_outputs(root: Path) -> dict[str, dict[str, Any]]:
    result = {}
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name != "lfm25_base_vocab16k_manifest_v1.json":
            if path.is_symlink():
                raise ValueError(f"output contains a symlink: {path}")
            result[str(path.relative_to(root)).replace(os.sep, "/")] = {
                "bytes": path.stat().st_size, "sha256": sha256_file(path),
            }
    return result


def copied_next_token_logits(logits: Any, ids: Sequence[int]) -> Any:
    """Gather next-token logit columns from a batch-one causal forward."""
    import torch
    if len(ids) < 2 or logits.ndim != 3 or tuple(logits.shape[:2]) != (1, len(ids)):
        raise ValueError("logit/ID sequence shapes differ or no next-token positions")
    indices = torch.as_tensor(ids[1:], dtype=torch.long, device=logits.device).view(1, len(ids)-1, 1)
    return logits[:, :-1, :].gather(2, indices).squeeze(-1)


def run_transplant(args: argparse.Namespace) -> dict[str, Any]:
    gate = verify_cuda_gate(args.admitted_receipt, args.admitted_receipt_sha256,
                            args.device)
    if args.source_model_dir is None:
        raise ValueError("--source-model-dir is required for a real model transplant")
    plan = validate_package(args.package_root, args.source_model_dir)
    _verify_source_weights(plan["source_weights_path"])
    output = args.output
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"create-only output path already exists: {output}")
    if not output.parent.is_dir() or output.parent.is_symlink():
        raise ValueError("output parent must already exist and may not be a symlink")

    # Weight hashing can take time; re-check admission and lease immediately
    # before the first CUDA model load so a once-fresh snapshot cannot go stale.
    gate = verify_cuda_gate(args.admitted_receipt, args.admitted_receipt_sha256,
                            args.device)

    import torch
    device = torch.device(args.device)
    if torch.cuda.device_count() != 1:
        raise ValueError("launch must expose exactly the admitted GPU UUID via CUDA_VISIBLE_DEVICES")
    # Recheck freshness and lease after CUDA initialization, immediately before
    # loading the first model weights.
    gate = verify_cuda_gate(args.admitted_receipt, args.admitted_receipt_sha256,
                            args.device)
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        str(args.source_model_dir), local_files_only=True, torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True, device_map=args.device,
    )
    model.eval()
    if model.__class__.__name__ != "Lfm2MoeForCausalLM":
        raise ValueError(f"unexpected loaded architecture class {model.__class__.__name__}")
    if tuple(model.get_input_embeddings().weight.shape) != (128_000, 2048):
        raise ValueError("loaded source embedding shape differs from pinned 8B Base")
    if model.get_input_embeddings().weight.device != device:
        raise ValueError("source embedding was not placed on the admitted device")

    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(plan["tokenizer_path"]))
    if tokenizer.get_vocab_size(with_added_tokens=True) != TARGET_VOCAB_SIZE:
        raise ValueError("effective target tokenizer size is not exactly 16,384")
    prompt = "A small language model learns from byte sequences. Numbers: 1 234 5678.\n"
    target_ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    if not target_ids:
        raise ValueError("synthetic forward fixture tokenized to an empty sequence")
    source_ids = target_to_source_ids(target_ids, plan["row_map_rows"])
    source_input = torch.tensor([source_ids], dtype=torch.long, device=device)
    with torch.inference_mode():
        source_logits = model(input_ids=source_input, use_cache=False).logits.float()
        baseline = copied_next_token_logits(source_logits, source_ids)

    source_weight = model.get_input_embeddings().weight
    target_weight = initialize_rows(source_weight, plan["row_map_rows"])
    import torch.nn as nn
    def embedding_factory(weight: Any, padding_idx: int) -> Any:
        module = nn.Embedding(weight.shape[0], weight.shape[1], padding_idx=padding_idx,
                              device=weight.device, dtype=weight.dtype)
        with torch.no_grad():
            module.weight.copy_(weight)
        return module
    apply_tied_weight_table(model, target_weight, plan["target_config"], embedding_factory)
    model.eval()
    target_input = torch.tensor([target_ids], dtype=torch.long, device=device)
    with torch.inference_mode():
        resized_logits = model(input_ids=target_input, use_cache=False).logits.float()
    copied = copied_next_token_logits(resized_logits, target_ids)
    max_abs = float((baseline - copied).abs().max().item()) if copied.numel() else 0.0
    mean_abs = float((baseline - copied).abs().mean().item()) if copied.numel() else 0.0
    if max_abs > args.forward_tolerance:
        raise ValueError(f"copied-id forward parity failed: max_abs={max_abs:.7g}")

    model.save_pretrained(output, safe_serialization=True, max_shard_size="5GB")
    shutil.copyfile(plan["tokenizer_path"], output / "tokenizer.json")
    shutil.copyfile(args.package_root / "tokenizer_config_8b.json", output / "tokenizer_config.json")
    result = {
        "schema": "tensor64-lfm25-base-vocab16k-transplant-v1",
        "label": LABEL,
        "model_id": SOURCE_MODEL_ID,
        "source_revision": SOURCE_REVISION,
        "row_map_build_revision": plan["row_map_build_revision"],
        "revision_compatibility_basis": plan["revision_compatibility_basis"],
        "source_weights_sha256": SOURCE_WEIGHTS_SHA256,
        "source_config_sha256": plan["source_config_sha256"],
        "tokenizer_sha256": plan["tokenizer_sha256"],
        "tokenizer_effective_vocab_size": tokenizer.get_vocab_size(with_added_tokens=True),
        "target_config_sha256": plan["target_config_sha256"],
        "row_map_sha256": plan["row_map_sha256"],
        "upstream_package_manifest_sha256": plan["manifest_sha256"],
        "hidden_size": 2048,
        "tied_embedding": True,
        "forward_proof": {"prompt": "synthetic; no corpus data", "target_positions": len(target_ids),
                          "max_abs_logit_error_on_copied_next_ids": max_abs,
                          "mean_abs_logit_error_on_copied_next_ids": mean_abs,
                          "tolerance": args.forward_tolerance},
        "hardware_gate": gate,
        "residuals": RESIDUALS,
        "quality_claim": "No heldout quality, data-cleanliness, or training claim; this is an initialization/forward proof only.",
    }
    result["output_files"] = _hash_outputs(output)
    (output / "lfm25_base_vocab16k_manifest_v1.json").write_text(
        json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package-root", type=Path, required=True)
    parser.add_argument("--source-model-dir", type=Path)
    parser.add_argument("--source-config", type=Path,
                        help="verified source config snapshot for CPU package validation only")
    parser.add_argument("--validate-only", action="store_true", help="hash/config checks; does not load model weights")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda:0",
                        help="use cuda:0 with CUDA_VISIBLE_DEVICES pinned to the admitted gpuUuid")
    parser.add_argument("--admitted-receipt", type=Path,
                        help="versioned launch receipt written atomically after admission and lease acquisition")
    parser.add_argument("--admitted-receipt-sha256",
                        help="receipt SHA-256 pinned by the trusted launch supervisor")
    parser.add_argument("--forward-tolerance", type=float, default=2e-2)
    args = parser.parse_args(argv)
    try:
        if args.validate_only:
            plan = validate_package(args.package_root, args.source_model_dir, args.source_config)
            print(json.dumps({"label": LABEL, "source_config_sha256": plan["source_config_sha256"],
                              "source_weights_sha256_expected": SOURCE_WEIGHTS_SHA256,
                              "source_weights_checked": False,
                              "target_tokenizer_sha256": plan["tokenizer_sha256"],
                              "row_map_sha256": plan["row_map_sha256"],
                              "target_vocab_size": TARGET_VOCAB_SIZE}, sort_keys=True))
            return 0
        if args.output is None:
            parser.error("--output is required unless --validate-only is used")
        result = run_transplant(args)
        print(json.dumps(result, ensure_ascii=False, sort_keys=True))
        return 0
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
