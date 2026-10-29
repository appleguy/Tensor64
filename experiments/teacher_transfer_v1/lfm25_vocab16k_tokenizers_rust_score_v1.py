#!/usr/bin/env python3
"""Exact Rust Tokenizers re-score for a temporary, role-limited text staging.

Outputs aggregate metrics only. It accepts just train, selection, and
confirmation folders, checks every staged item hash, and never opens lockbox.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

from tokenizers import Tokenizer, __version__ as tokenizers_version


EXPECTED_TOKENIZERS = {
    "lfm_source_125k": "c4687c0046da6579aba6f9aa713e9bed61e5fd210b0e012028ae57751d028689",
    "lfm_global_mass16k": "893dc5871adad81eb4b9526b652e7b4b24043a2e95a47e72cfdbddafee0cf356",
    "lightning16k": "b6f63c50d653ef599d101e892776483d4b776c77a848c030feef307fc55a8b98",
}
EXPECTED_ROLES = {"train": 4096, "selection": 499, "confirmation": 2499}
EXPECTED_ROLE_BYTES = {"train": 16_344_028, "selection": 2_588_362, "confirmation": 8_660_815}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def byte_decoder() -> dict[str, int]:
    visible = list(range(ord("!"), ord("~") + 1))
    visible += list(range(ord("¡"), ord("¬") + 1))
    visible += list(range(ord("®"), ord("ÿ") + 1))
    codepoints = list(visible)
    missing = 0
    for byte in range(256):
        if byte not in visible:
            visible.append(byte)
            codepoints.append(256 + missing)
            missing += 1
    return {chr(codepoint): byte for byte, codepoint in zip(visible, codepoints)}


BYTE_FROM_GLYPH = byte_decoder()


class RustEncoder:
    def __init__(self, path: Path, expected_sha: str):
        self.path = path
        self.sha256 = sha256_file(path)
        if self.sha256 != expected_sha:
            raise ValueError(f"tokenizer hash mismatch for {path.name}: {self.sha256}")
        self.tokenizer = Tokenizer.from_file(str(path))
        raw = json.loads(path.read_text(encoding="utf-8"))
        self.vocab = self.tokenizer.get_vocab(with_added_tokens=True)
        self.id_to_token = {i: token for token, i in self.vocab.items()}
        if set(self.id_to_token) != set(range(len(self.id_to_token))):
            raise ValueError(f"tokenizer ids are not contiguous: {path.name}")
        self.added_by_id: dict[int, str] = {}
        for item in raw.get("added_tokens", []):
            self.added_by_id[int(item["id"])] = item["content"]
        self.unk_token = raw.get("model", {}).get("unk_token")

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=False)

    def token_bytes(self, token_id: int) -> bytes:
        if token_id in self.added_by_id:
            return self.added_by_id[token_id].encode("utf-8", "strict")
        token = self.id_to_token[token_id]
        try:
            return bytes(BYTE_FROM_GLYPH[ch] for ch in token)
        except KeyError as exc:
            raise ValueError(f"non-ByteLevel token without AddedToken record at id {token_id}") from exc

    def boundaries(self, ids: list[int], byte_length: int) -> set[int]:
        offset = 0
        result: set[int] = set()
        for token_id in ids:
            offset += len(self.token_bytes(token_id))
            result.add(offset)
        if offset != byte_length:
            raise ValueError(f"token bytes do not reconstruct input bytes: {offset} != {byte_length}")
        return result


def load_stage(stage_root: Path) -> tuple[dict[str, list[str]], dict[str, str]]:
    manifest = json.loads((stage_root / "stage_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("label") != "UNCLEAN" or manifest.get("lockbox_included") is not False:
        raise ValueError("stage manifest integrity disposition is invalid")
    texts: dict[str, list[str]] = {}
    key_digests: dict[str, str] = {}
    for role, expected_count in EXPECTED_ROLES.items():
        info = manifest.get("roles", {}).get(role)
        if not info or info.get("count") != expected_count or info.get("utf8_bytes") != EXPECTED_ROLE_BYTES[role]:
            raise ValueError(f"staged role count/byte mismatch for {role}")
        docs: list[str] = []
        key_hash = hashlib.sha256()
        for i, record in enumerate(info["records"]):
            path = stage_root / "roles" / role / record["filename"]
            if path.parent.resolve() != (stage_root / "roles" / role).resolve():
                raise ValueError("unsafe staged path")
            raw = path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != record["normalized_sha256"]:
                raise ValueError(f"staged text hash mismatch for {role} row {i}")
            text = raw.decode("utf-8", "strict")
            if text.encode("utf-8", "strict") != raw:
                raise ValueError(f"UTF-8 round-trip failed for {role} row {i}")
            docs.append(text)
            key_hash.update(record["item_key_sha256"].encode("ascii") + b"\n")
        if len(docs) != expected_count:
            raise ValueError(f"staged document count mismatch for {role}")
        texts[role] = docs
        key_digests[role] = key_hash.hexdigest()
    if set(manifest.get("roles", {})) != set(EXPECTED_ROLES):
        raise ValueError("stage includes an unauthorized role; only train/selection/confirmation are allowed")
    return texts, key_digests


def digit_groups(encoder: RustEncoder, docs: list[str]) -> dict[str, dict[str, int]]:
    counts = {"1": {"groups": 0, "tokens": 0, "single_token_groups": 0},
              "2": {"groups": 0, "tokens": 0, "single_token_groups": 0},
              "3": {"groups": 0, "tokens": 0, "single_token_groups": 0}}
    for text in docs:
        for match in re.finditer(r"\d+", text):
            run = match.group(0)
            for start in range(0, len(run), 3):
                part = run[start:start + 3]
                bucket = counts[str(len(part))]
                n = len(encoder.encode(part))
                bucket["groups"] += 1
                bucket["tokens"] += n
                bucket["single_token_groups"] += int(n == 1)
    return counts


def score_role(docs: list[str], teacher: RustEncoder,
               candidates: dict[str, RustEncoder]) -> dict[str, Any]:
    stats = {name: {"documents": 0, "utf8_bytes": 0, "tokens": 0,
                    "shared_boundary_count": 0, "target_boundary_count": 0,
                    "roundtrip_documents": 0, "special_token_counts": {}}
             for name in candidates}
    teacher_total = {"documents": 0, "utf8_bytes": 0, "tokens": 0, "roundtrip_documents": 0}
    for doc_index, text in enumerate(docs):
        raw_bytes = text.encode("utf-8", "strict")
        teacher_ids = teacher.encode(text)
        if teacher.decode(teacher_ids) != text:
            raise ValueError(f"teacher round-trip failed at role document {doc_index}")
        teacher_boundaries = teacher.boundaries(teacher_ids, len(raw_bytes))
        teacher_total["documents"] += 1
        teacher_total["utf8_bytes"] += len(raw_bytes)
        teacher_total["tokens"] += len(teacher_ids)
        teacher_total["roundtrip_documents"] += 1
        for name, encoder in candidates.items():
            ids = encoder.encode(text)
            if encoder.decode(ids) != text:
                raise ValueError(f"{name} round-trip failed at role document {doc_index}")
            boundaries = encoder.boundaries(ids, len(raw_bytes))
            row = stats[name]
            row["documents"] += 1
            row["utf8_bytes"] += len(raw_bytes)
            row["tokens"] += len(ids)
            row["shared_boundary_count"] += len(teacher_boundaries & boundaries)
            row["target_boundary_count"] += len(boundaries)
            row["roundtrip_documents"] += 1
            for token_id in ids:
                special = encoder.added_by_id.get(token_id)
                if special is not None:
                    row["special_token_counts"][special] = row["special_token_counts"].get(special, 0) + 1
    for name, row in stats.items():
        row["bytes_per_token"] = row["utf8_bytes"] / row["tokens"]
        row["pooled_shared_boundary_eligibility"] = row["shared_boundary_count"] / row["target_boundary_count"]
    return {"lfm_source_125k": {
                **teacher_total,
                "bytes_per_token": teacher_total["utf8_bytes"] / teacher_total["tokens"]},
            **stats}


def build_report(stage_root: Path, tokenizers: dict[str, Path]) -> dict[str, Any]:
    texts, key_digests = load_stage(stage_root)
    encoders = {name: RustEncoder(path, EXPECTED_TOKENIZERS[name]) for name, path in tokenizers.items()}
    teacher = encoders["lfm_source_125k"]
    candidates = {name: encoders[name] for name in ("lfm_global_mass16k", "lightning16k")}
    roles = {role: score_role(docs, teacher, candidates) for role, docs in texts.items()}
    lfm_vocab = encoders["lfm_global_mass16k"].vocab
    lightning_vocab = encoders["lightning16k"].vocab
    source_vocab = teacher.vocab
    exact = {
        name: {"target_rows": len(vocab), "exact_source_token_strings": sum(t in source_vocab for t in vocab),
               "unmatched": sum(t not in source_vocab for t in vocab)}
        for name, vocab in (("lfm_global_mass16k", lfm_vocab), ("lightning16k", lightning_vocab))
    }
    lfm_specials = encoders["lfm_global_mass16k"].added_by_id
    source_data = json.loads(tokenizers["lfm_global_mass16k"].read_text(encoding="utf-8"))
    source_added = {row["content"]: int(row["id"]) for row in source_data.get("added_tokens", [])}
    teacher_data = json.loads(tokenizers["lfm_source_125k"].read_text(encoding="utf-8"))
    teacher_added = {row["content"]: int(row["id"]) for row in teacher_data.get("added_tokens", [])}
    target_added = {content: token_id for token_id, content in lfm_specials.items()}
    if source_added.keys() != target_added.keys():
        raise ValueError("final LFM tokenizer does not preserve the same AddedToken strings")
    special_map = {token: {"source_id": teacher_added.get(token), "target_id": target_added.get(token)}
                   for token in ("<|pad|>", "<|startoftext|>", "<|endoftext|>", "<|im_start|>", "<|im_end|>")}
    digit_fixtures = {}
    for name, encoder in candidates.items():
        samples = {}
        for text in ("1", "12", "123", "1234", "123456789"):
            ids = encoder.encode(text)
            if encoder.decode(ids) != text:
                raise ValueError(f"digit round-trip failed for {name}")
            samples[text] = {"tokens": len(ids), "ids": ids}
        digit_fixtures[name] = samples
    return {
        "schema": "tensor64-lfm25-vocab16k-rust-tokenizers-panel-score-v1",
        "label": "UNCLEAN",
        "tokenizers_library": {"name": "tokenizers", "version": tokenizers_version,
                               "implementation": "Rust Tokenizers Python binding"},
        "inputs": {"role_stage_manifest_sha256": sha256_file(stage_root / "stage_manifest.json"),
                   "tokenizer_sha256": {name: EXPECTED_TOKENIZERS[name] for name in tokenizers},
                   "role_item_key_sequence_sha256": key_digests,
                   "role_counts": EXPECTED_ROLES,
                   "role_bytes": EXPECTED_ROLE_BYTES,
                   "training_selection_panel": "first 4,096 normalized items in pinned train receipt; selection and confirmation are reporting-only"},
        "roles": roles,
        "exact_string_map": exact,
        "specials": {"source_added_token_count": len(teacher_added),
                     "target_added_token_count": len(target_added),
                     "preserved_added_token_count": len(set(teacher_added) & set(target_added)),
                     "core_special_ids": special_map,
                     "unknown_token": source_data.get("model", {}).get("unk_token")},
        "digit_fixtures": digit_fixtures,
        "lockbox": {"opened": False, "used": False, "scored": False},
        "residuals": [
            "178 train-role and 4 validation-role historical HMAC hits remain unmapped.",
            "297 train-role and 2 selection-role lexical candidates remain excluded by the current sidecar.",
            "No complete semantic, source-family, or all-turn SFT contamination audit is claimed.",
        ],
        "limits": ["No model weights or softmax outputs were loaded.",
                   "Selection and confirmation remain evaluation-only and are not training inputs."],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-root", type=Path, required=True)
    parser.add_argument("--source-tokenizer", type=Path, required=True)
    parser.add_argument("--target-tokenizer", type=Path, required=True)
    parser.add_argument("--lightning-tokenizer", type=Path, required=True)
    args = parser.parse_args()
    report = build_report(args.stage_root, {
        "lfm_source_125k": args.source_tokenizer,
        "lfm_global_mass16k": args.target_tokenizer,
        "lightning16k": args.lightning_tokenizer,
    })
    print(json.dumps(report, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
