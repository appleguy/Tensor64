#!/usr/bin/env python3
"""Re-encode the pinned Q16 train and tuning splits with the Lightning 16K tokenizer.

The source export is token IDs only. Each source document is decoded in memory,
checked against its selected-document SHA-256, re-encoded, and checked for exact
text round trip. The output contains token IDs and hash/count manifests only.
It never writes decoded corpus text.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
from array import array
from pathlib import Path
from typing import Iterable

import numpy as np
import tokenizers
from tokenizers import Tokenizer


SOURCE_EXPORT_SHA256 = "8ad1a062a00622dab959b33a62c0a8ba6c6e3af4292184f1baf976d8afca0d4f"
SOURCE_TOKENIZER_SHA256 = "69582074375f349f9233cac95cd5f8e554cb6f8c2f5d32c45a26c0efaf17ed8a"
TARGET_TOKENIZER_SHA256 = "1888c8595d7dc066e7ebc13b15d84f8bac1349ad8d8b6a8ffe38a0df7f1843db"
SCHEMA = "t64-q16-lightning16k-reencode-v1"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def json_bytes(value: object) -> bytes:
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()


class TokenShardWriter:
    def __init__(self, out: Path, stem: str, tokens_per_shard: int) -> None:
        self.out = out
        self.stem = stem
        self.tokens_per_shard = tokens_per_shard
        self.total_tokens = 0
        self.shard_index = -1
        self.in_shard = 0
        self.file = None
        self.shards: list[dict[str, object]] = []

    def _open_next(self) -> None:
        if self.file is not None:
            self.file.close()
        self.shard_index += 1
        name = f"{self.stem}_{self.shard_index:04d}.bin"
        self.file = (self.out / name).open("xb")
        self.in_shard = 0
        self.shards.append({"filename": name, "token_count": 0})

    def write(self, ids: list[int]) -> tuple[int, int]:
        if sys.byteorder != "little":
            raise RuntimeError("uint16 output requires a little-endian host")
        start = self.total_tokens
        remaining = ids
        offset = 0
        while offset < len(remaining):
            if self.file is None or self.in_shard == self.tokens_per_shard:
                self._open_next()
            take = min(len(remaining) - offset, self.tokens_per_shard - self.in_shard)
            chunk = array("H", remaining[offset:offset + take])
            self.file.write(chunk.tobytes())
            self.in_shard += take
            self.total_tokens += take
            self.shards[-1]["token_count"] = int(self.shards[-1]["token_count"]) + take
            offset += take
        return start, len(ids)

    def close(self) -> list[dict[str, object]]:
        if self.file is not None:
            self.file.flush()
            os.fsync(self.file.fileno())
            self.file.close()
            self.file = None
        cumulative = 0
        for row in self.shards:
            path = self.out / str(row["filename"])
            cumulative += int(row["token_count"])
            row["cumulative_tokens"] = cumulative
            row["bytes"] = path.stat().st_size
            row["sha256"] = sha256_file(path)
        return self.shards


def read_global_span(shards: list[np.memmap], start: int, length: int,
                     tokens_per_shard: int) -> list[int]:
    ids: list[int] = []
    cursor = start
    left = length
    while left:
        shard_index, offset = divmod(cursor, tokens_per_shard)
        take = min(left, len(shards[shard_index]) - offset)
        ids.extend(int(x) for x in shards[shard_index][offset:offset + take])
        cursor += take
        left -= take
    return ids


def source_text(tok: Tokenizer, ids: list[int], eos_id: int, expected_sha: str,
                label: str) -> str:
    if not ids or ids[-1] != eos_id:
        raise ValueError(f"{label}: missing source EOS")
    text = tok.decode(ids[:-1], skip_special_tokens=False)
    actual_sha = hashlib.sha256(text.encode("utf-8", "strict")).hexdigest()
    if actual_sha != expected_sha:
        raise ValueError(f"{label}: decoded source SHA does not match selected manifest")
    if tok.encode(text, add_special_tokens=False).ids != ids[:-1]:
        raise ValueError(f"{label}: source tokenizer round trip failed")
    return text


def encode_target(tok: Tokenizer, text: str, eos_id: int, label: str) -> list[int]:
    ids = tok.encode(text, add_special_tokens=False).ids
    if not ids or min(ids) < 0 or max(ids) >= tok.get_vocab_size():
        raise ValueError(f"{label}: target token IDs outside vocabulary")
    if tok.decode(ids, skip_special_tokens=False) != text:
        raise ValueError(f"{label}: target tokenizer round trip failed")
    return [*ids, eos_id]


def load_hashes(path: Path, expected_count: int) -> list[str]:
    values = [line.strip() for line in path.read_text(encoding="ascii").splitlines() if line.strip()]
    if len(values) != expected_count or len(set(values)) != expected_count:
        raise ValueError(f"{path.name}: count or uniqueness mismatch")
    if any(len(v) != 64 or any(c not in "0123456789abcdef" for c in v) for v in values):
        raise ValueError(f"{path.name}: expected lowercase SHA-256 rows")
    return values


def write_doc_arrays(out: Path, stem: str, starts: list[int], lengths: list[int],
                     byte_counts: list[int], token_counts: list[int], hashes: list[str]) -> None:
    np.save(out / f"{stem}.doc_spans.start.npy", np.asarray(starts, dtype="<i8"), allow_pickle=False)
    np.save(out / f"{stem}.doc_spans.length.npy", np.asarray(lengths, dtype="<i8"), allow_pickle=False)
    np.save(out / f"{stem}.doc_utf8_bytes.npy", np.asarray(byte_counts, dtype="<u4"), allow_pickle=False)
    np.save(out / f"{stem}.doc_token_counts.npy", np.asarray(token_counts, dtype="<u4"), allow_pickle=False)
    (out / f"{stem}.doc_hashes_sha256.txt").write_text("".join(h + "\n" for h in hashes), encoding="ascii")


def process_train(source: Path, out: Path, old: Tokenizer, new: Tokenizer,
                  eos_old: int, eos_new: int, tokens_per_shard: int) -> dict[str, object]:
    manifest_path = source / "export_manifest.json"
    source_manifest_sha = sha256_file(manifest_path)
    if source_manifest_sha != SOURCE_EXPORT_SHA256:
        raise ValueError("Q16 source export manifest changed")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("tokenizer", {}).get("sha256") != SOURCE_TOKENIZER_SHA256:
        raise ValueError("source tokenizer SHA differs from pinned Q16 export")
    if old.get_vocab_size() != 16384 or new.get_vocab_size() != 16384:
        raise ValueError("both source and target tokenizers must have 16,384 entries")
    spans_start = np.load(source / "train.doc_spans.start.npy", mmap_mode="r")
    spans_len = np.load(source / "train.doc_spans.length.npy", mmap_mode="r")
    q16_counts = np.load(source / "doc_q16_tokens.npy", mmap_mode="r")
    bytes_counts = np.load(source / "doc_utf8_bytes.npy", mmap_mode="r")
    hashes = load_hashes(source / "selected_doc_hashes.txt", int(manifest["outputs"]["train"]["documents"]))
    count = len(hashes)
    if not (len(spans_start) == len(spans_len) == len(q16_counts) == len(bytes_counts) == count):
        raise ValueError("Q16 training sidecars have inconsistent row counts")
    if old.token_to_id("<|endoftext|>") != eos_old or new.token_to_id("<|endoftext|>") != eos_new:
        raise ValueError("unexpected EOS token IDs")
    source_shards = [
        np.memmap(source / row["filename"], mode="r", dtype="<u2")
        for row in manifest["train_shards"]
    ]
    source_tokens_per_shard = int(manifest["training_sharding"]["tokens_per_shard"])
    writer = TokenShardWriter(out, "train", tokens_per_shard)
    starts: list[int] = []
    lengths: list[int] = []
    byte_counts_out: list[int] = []
    token_counts_out: list[int] = []
    tokens_without_eos = 0
    eos_in_body = 0
    for i, expected_sha in enumerate(hashes):
        start = int(spans_start[i])
        length = int(spans_len[i])
        if length != int(q16_counts[i]) + 1:
            raise ValueError(f"train row {i}: source token count sidecar mismatch")
        ids_old = read_global_span(source_shards, start, length, source_tokens_per_shard)
        label = f"train row {i}"
        text = source_text(old, ids_old, eos_old, expected_sha, label)
        raw_bytes = len(text.encode("utf-8", "strict"))
        if raw_bytes != int(bytes_counts[i]):
            raise ValueError(f"{label}: source byte count sidecar mismatch")
        ids_new = encode_target(new, text, eos_new, label)
        body = ids_new[:-1]
        eos_in_body += body.count(eos_new)
        out_start, out_length = writer.write(ids_new)
        starts.append(out_start)
        lengths.append(out_length)
        byte_counts_out.append(raw_bytes)
        token_counts_out.append(len(body))
        tokens_without_eos += len(body)
        if (i + 1) % 25000 == 0:
            print(f"TRAIN_PROGRESS documents={i + 1}/{count} target_tokens={tokens_without_eos}", flush=True)
    shards = writer.close()
    write_doc_arrays(out, "train", starts, lengths, byte_counts_out, token_counts_out, hashes)
    return {
        "documents": count,
        "utf8_bytes": sum(byte_counts_out),
        "tokens_without_eos": tokens_without_eos,
        "tokens_with_eos": writer.total_tokens,
        "eos_id": eos_new,
        "eos_tokens_inside_text": eos_in_body,
        "source_manifest_sha256": source_manifest_sha,
        "source_selected_hashes_sha256": sha256_file(source / "selected_doc_hashes.txt"),
        "source_roundtrip_verified_documents": count,
        "target_roundtrip_verified_documents": count,
        "shards": shards,
    }


def process_tuning(source_root: Path, out: Path, old: Tokenizer, new: Tokenizer,
                   eos_old: int, eos_new: int, tokens_per_shard: int) -> dict[str, object]:
    source = source_root / "tuning"
    receipt_path = source / "tuning_receipt.json"
    receipt = json.loads(receipt_path.read_text())
    if receipt.get("train_export_manifest_sha256") != SOURCE_EXPORT_SHA256:
        raise ValueError("Q16 tuning split is not bound to the pinned train export")
    if receipt.get("input_sha256", {}).get("q16_tokenizer") != SOURCE_TOKENIZER_SHA256:
        raise ValueError("Q16 tuning split tokenizer SHA differs from the pinned source")
    count = int(receipt["selected_documents"])
    hashes = load_hashes(source / "tuning_doc_hashes.txt", count)
    q16_counts = np.load(source / "doc_q16_tokens.npy", mmap_mode="r")
    byte_counts = np.load(source / "doc_utf8_bytes.npy", mmap_mode="r")
    source_tokens = np.memmap(source / "val.bin", mode="r", dtype="<u2")
    if not (len(q16_counts) == len(byte_counts) == count):
        raise ValueError("Q16 tuning sidecars have inconsistent row counts")
    writer = TokenShardWriter(out, "selection", tokens_per_shard)
    starts: list[int] = []
    lengths: list[int] = []
    byte_counts_out: list[int] = []
    token_counts_out: list[int] = []
    cursor = 0
    tokens_without_eos = 0
    eos_in_body = 0
    for i, expected_sha in enumerate(hashes):
        length = int(q16_counts[i]) + 1
        ids_old = [int(x) for x in source_tokens[cursor:cursor + length]]
        cursor += length
        label = f"selection row {i}"
        text = source_text(old, ids_old, eos_old, expected_sha, label)
        raw_bytes = len(text.encode("utf-8", "strict"))
        if raw_bytes != int(byte_counts[i]):
            raise ValueError(f"{label}: source byte count sidecar mismatch")
        ids_new = encode_target(new, text, eos_new, label)
        body = ids_new[:-1]
        eos_in_body += body.count(eos_new)
        out_start, out_length = writer.write(ids_new)
        starts.append(out_start)
        lengths.append(out_length)
        byte_counts_out.append(raw_bytes)
        token_counts_out.append(len(body))
        tokens_without_eos += len(body)
    if cursor != len(source_tokens):
        raise ValueError("Q16 tuning token stream has unclaimed trailing tokens")
    shards = writer.close()
    write_doc_arrays(out, "selection", starts, lengths, byte_counts_out, token_counts_out, hashes)
    return {
        "documents": count,
        "utf8_bytes": sum(byte_counts_out),
        "tokens_without_eos": tokens_without_eos,
        "tokens_with_eos": writer.total_tokens,
        "eos_id": eos_new,
        "eos_tokens_inside_text": eos_in_body,
        "source_receipt_sha256": sha256_file(receipt_path),
        "source_selected_hashes_sha256": sha256_file(source / "tuning_doc_hashes.txt"),
        "source_roundtrip_verified_documents": count,
        "target_roundtrip_verified_documents": count,
        "shards": shards,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-root", type=Path, required=True,
                    help="Q16 root with export/ and tuning/ directories")
    ap.add_argument("--source-tokenizer", type=Path, required=True,
                    help="the Q16 tokenizer pinned by source export")
    ap.add_argument("--target-tokenizer", type=Path, required=True,
                    help="rebuilt Lightning 16K tokenizer JSON")
    ap.add_argument("--out", type=Path, required=True, help="new private output directory; create-only")
    ap.add_argument("--tokens-per-shard", type=int, default=25_000_000)
    args = ap.parse_args()
    if args.out.exists() or args.out.is_symlink():
        raise FileExistsError(f"create-only output already exists: {args.out}")
    if not args.out.parent.is_dir() or args.out.parent.is_symlink():
        raise ValueError("output parent must exist and may not be a symlink")
    if args.tokens_per_shard <= 0:
        raise ValueError("tokens-per-shard must be positive")
    source_manifest_path = args.source_root / "export" / "export_manifest.json"
    if sha256_file(source_manifest_path) != SOURCE_EXPORT_SHA256:
        raise ValueError("unexpected Q16 source export manifest SHA")
    if sha256_file(args.source_tokenizer) != SOURCE_TOKENIZER_SHA256:
        raise ValueError("unexpected source Q16 tokenizer SHA")
    if sha256_file(args.target_tokenizer) != TARGET_TOKENIZER_SHA256:
        raise ValueError("unexpected Lightning 16K tokenizer SHA")
    old = Tokenizer.from_file(str(args.source_tokenizer))
    new = Tokenizer.from_file(str(args.target_tokenizer))
    eos_old = old.token_to_id("<|endoftext|>")
    eos_new = new.token_to_id("<|endoftext|>")
    if eos_old is None or eos_new is None:
        raise ValueError("source and target tokenizers must both define <|endoftext|>")
    args.out.mkdir(mode=0o700)
    try:
        train = process_train(args.source_root / "export", args.out, old, new,
                              eos_old, eos_new, args.tokens_per_shard)
        selection = process_tuning(args.source_root, args.out, old, new,
                                   eos_old, eos_new, args.tokens_per_shard)
        output_files = {}
        for path in sorted(args.out.iterdir()):
            if path.is_file() and path.name != "reencode_manifest.json":
                output_files[path.name] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
        result = {
            "schema": SCHEMA,
            "source_export_manifest_sha256": SOURCE_EXPORT_SHA256,
            "source_tokenizer_sha256": SOURCE_TOKENIZER_SHA256,
            "target_tokenizer_sha256": TARGET_TOKENIZER_SHA256,
            "target_vocab_size": new.get_vocab_size(),
            "eos_token_id": eos_new,
            "privacy": {"raw_text_written": False, "token_ids_only": True,
                        "urls_written": False, "per_document_metadata_written": False},
            "train": train,
            "selection": selection,
            "toolchain": {"python": platform.python_version(), "numpy": np.__version__,
                          "tokenizers": tokenizers.__version__},
            "output_files": output_files,
        }
        manifest_path = args.out / "reencode_manifest.json"
        manifest_path.write_bytes(json_bytes(result))
        print(json.dumps({"manifest": str(manifest_path),
                          "manifest_sha256": sha256_file(manifest_path),
                          "train_documents": train["documents"],
                          "train_tokens": train["tokens_with_eos"],
                          "selection_documents": selection["documents"],
                          "selection_tokens": selection["tokens_with_eos"],
                          "target_tokenizer_sha256": TARGET_TOKENIZER_SHA256,
                          "raw_text_written": False}, sort_keys=True), flush=True)
    except BaseException:
        # Preserve any partial output as private evidence; do not silently remove it.
        raise


if __name__ == "__main__":
    main()
