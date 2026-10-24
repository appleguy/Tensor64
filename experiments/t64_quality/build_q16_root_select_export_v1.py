#!/usr/bin/env python3
"""Select G1 train documents, re-tokenize with Q16, and publish a token-only export.

Python is used because the canonical conversion uses Hugging Face tokenizers and
NumPy's memory-mapped G1 arrays. The source root and all tokenizer files are
read-only. The output is create-only and atomically published from a sibling temp.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import struct
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import tokenizers
from tokenizers import Tokenizer

try:
    from experiments.t64_quality.document_corpus_view_v1 import METADATA_DTYPE
    from experiments.t64_quality.export_view_slice_v1 import (
        _manifest_sha as _export_manifest_sha,
        _read_json as _export_read_json,
        _safe_child as _export_safe_child,
        _sha256 as _export_sha256,
    )
except ModuleNotFoundError:  # direct script invocation
    from document_corpus_view_v1 import METADATA_DTYPE
    from export_view_slice_v1 import (
        _manifest_sha as _export_manifest_sha,
        _read_json as _export_read_json,
        _safe_child as _export_safe_child,
        _sha256 as _export_sha256,
    )


EXPORT_SCHEMA = "t64-public-token-slice-export-v1"
SOURCE_RECEIPT_SCHEMA = "t64-q16-selected-training-doc-hashes-v1"
SELECTION_SCHEMA = "t64-q16-train-selection-receipt-v1"
Q16_TOKENIZER_SHA256 = "69582074375f349f9233cac95cd5f8e554cb6f8c2f5d32c45a26c0efaf17ed8a"
FROZEN8K_TOKENIZER_SHA256 = "1e2fcb265493ce7ae4231d4501e671123e0d946fdbeda24c87ed3b4968e3cb66"
G1_ROOT_MANIFEST_SHA256 = "60ba2d8707c81f033c53284d8566287377cba53af93e396b2ea7401fbbdf35e2"
G1_TRAIN_VIEW_INDEX_SHA256 = "796d1fe80cad3d0ba1e796218943cdef5a7f41e11bd3b32e65b96b813f6c23b9"
HELDOUT_CANDIDATE_SHA256 = "a151d87af9cdc0ca5004bb6a285b8b0daa15f1b8f550f05e961aded7af4d538b"
TAG = b"q16-train-select-v1\x00"
SHARD_TOKENS = 25_000_000
PREFIX_BYTES = (20_000_000, 80_000_000, 200_000_000, 800_000_000)


def sha256_file(path: Path) -> str:
    return _export_sha256(path)


def json_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=True,
                       allow_nan=False) + "\n").encode("ascii")


def _registered_sha(files: dict[str, Any], name: str) -> str:
    value = _export_manifest_sha(files, name)
    if not isinstance(value, str) or len(value) != 64:
        raise ValueError(f"root manifest has no SHA-256 for {name}")
    return value


def _safe_root_file(root: Path, files: dict[str, Any], name: str) -> Path:
    path = _export_safe_child(root, name, f"G1 file {name}")
    expected = _registered_sha(files, name)
    if sha256_file(path) != expected:
        raise ValueError(f"G1 file SHA-256 mismatch: {name}")
    entry = files.get(name)
    if isinstance(entry, dict) and entry.get("bytes") != path.stat().st_size:
        raise ValueError(f"G1 file byte count mismatch: {name}")
    return path


def _load_inputs(root_path: Path, view_receipt_path: Path, candidate_path: Path | None,
                 frozen8k_path: Path, q16_path: Path | None,
                 q16_sha256: str | None = None) -> dict[str, Any]:
    root = root_path
    if root.is_symlink() or not root.is_dir():
        raise ValueError("invalid G1 root")
    manifest_path = _export_safe_child(root, "build_manifest.json", "G1 manifest")
    manifest_sha = sha256_file(manifest_path)
    if manifest_sha != G1_ROOT_MANIFEST_SHA256:
        raise ValueError("G1 root manifest SHA does not match the frozen trial input")
    manifest, _ = _export_read_json(manifest_path)
    if manifest.get("schema") != "t64-document-superset-root-v1" or manifest.get("pretrain_only") is not True:
        raise ValueError("unsupported G1 root manifest")
    if manifest.get("tokenizer", {}).get("vocab_size") != 8192 or manifest["tokenizer"].get("dtype") != "uint16":
        raise ValueError("G1 root must use the frozen 8192-token uint16 tokenizer")
    if manifest.get("tokenizer", {}).get("sha256") != FROZEN8K_TOKENIZER_SHA256:
        raise ValueError("G1 root tokenizer SHA does not match the frozen 8K tokenizer")
    if frozen8k_path.is_symlink() or not frozen8k_path.is_file() or sha256_file(frozen8k_path) != FROZEN8K_TOKENIZER_SHA256:
        raise ValueError("frozen 8K tokenizer SHA mismatch")
    expected_q16 = q16_sha256 or Q16_TOKENIZER_SHA256
    if q16_path is not None and (q16_path.is_symlink() or not q16_path.is_file() or
                                 sha256_file(q16_path) != expected_q16):
        raise ValueError("Q16 tokenizer SHA mismatch")

    candidate = None
    candidate_sha = None
    heldout: list[str] = []
    if candidate_path is not None:
        candidate = json.loads(candidate_path.read_text(encoding="utf-8"))
        candidate_sha = sha256_file(candidate_path)
        if candidate_sha != HELDOUT_CANDIDATE_SHA256:
            raise ValueError("heldout candidate file SHA does not match the frozen trial input")
        if candidate.get("schema") != "t64-q16-bpb-document-candidate-v1":
            raise ValueError("unsupported heldout candidate schema")
        rows = candidate.get("rows")
        if (not isinstance(rows, list) or len(rows) != 1024 or
                any(not isinstance(row, dict) for row in rows)):
            raise ValueError("candidate must contain 1024 rows")
        heldout = [row.get("doc_sha256") for row in rows]
        if any(not isinstance(value, str) or len(value) != 64 for value in heldout) or len(set(heldout)) != 1024:
            raise ValueError("candidate must contain 1024 unique document hashes")
        try:
            for value in heldout:
                bytes.fromhex(value)
        except ValueError as exc:
            raise ValueError("candidate contains an invalid document hash") from exc
        if candidate.get("root_manifest_sha256") != manifest_sha:
            raise ValueError("candidate and G1 root manifest SHA differ")
        if candidate.get("q16_tokenizer_sha256") != expected_q16:
            raise ValueError("candidate and Q16 tokenizer SHA differ")
        if sum(int(row["utf8_bytes"]) for row in rows) != candidate["counts"]["utf8_bytes_total"]:
            raise ValueError("candidate byte count mismatch")
        if sum(int(row["q16_tokens_excluding_eos"]) for row in rows) != candidate["counts"]["q16_tokens_no_eos"]:
            raise ValueError("candidate token count mismatch")

    files = manifest.get("files")
    if not isinstance(files, dict):
        raise ValueError("G1 root manifest files field is invalid")
    names = ("general.bin", "general.doc_spans.start.npy", "general.doc_spans.length.npy",
             "general.doc_spans.metadata.npy", "general.doc_spans.sha256.bin")
    paths = {name: _safe_root_file(root, files, name) for name in names}
    arrays = {
        "start": np.load(paths["general.doc_spans.start.npy"], mmap_mode="r", allow_pickle=False),
        "length": np.load(paths["general.doc_spans.length.npy"], mmap_mode="r", allow_pickle=False),
        "metadata": np.load(paths["general.doc_spans.metadata.npy"], mmap_mode="r", allow_pickle=False),
    }
    docs = manifest.get("docs")
    if any(a.ndim != 1 or a.shape != (docs,) for a in arrays.values()):
        raise ValueError("G1 span arrays must have one row per document")
    if arrays["start"].dtype != np.dtype("<i8") or arrays["length"].dtype != np.dtype("<i8"):
        raise ValueError("G1 span arrays must use little-endian int64")
    if arrays["metadata"].dtype != METADATA_DTYPE:
        raise ValueError("G1 metadata dtype does not match frozen schema")
    if paths["general.doc_spans.sha256.bin"].stat().st_size != docs * 32:
        raise ValueError("G1 document SHA sidecar geometry mismatch")
    if paths["general.bin"].stat().st_size != manifest.get("tokens") * 2:
        raise ValueError("G1 token file geometry mismatch")

    receipt = json.loads(view_receipt_path.read_text(encoding="utf-8"))
    if (receipt.get("schema") != "t64-document-view-receipt-v1" or
            receipt.get("split") != "train" or receipt.get("family") != "general" or
            receipt.get("root_manifest_sha256") != manifest_sha or
            receipt.get("selection_order") != "ascending global document ordinal" or
            receipt.get("index_dtype") != "little-endian int64 global document ordinal"):
        raise ValueError("unsupported or mismatched train view receipt")
    def view_child(name: str, sha_key: str) -> Path:
        rel = Path(receipt.get(name, ""))
        if not name or rel.is_absolute() or ".." in rel.parts:
            raise ValueError("view receipt path must stay inside its folder")
        path = _export_safe_child(view_receipt_path.parent, rel.as_posix(), "train view file")
        if sha256_file(path) != receipt.get(sha_key):
            raise ValueError("train view file is missing or its SHA differs from receipt")
        return path
    index_path = view_child("index_path", "index_sha256")
    ordinals = np.load(index_path, mmap_mode="r", allow_pickle=False)
    if ordinals.ndim != 1 or ordinals.dtype != np.dtype("<i8") or len(ordinals) != receipt.get("index_count"):
        raise ValueError("train view ordinal index geometry mismatch")
    if len(ordinals) == 0 or int(ordinals[0]) < 0 or int(ordinals[-1]) >= docs or np.any(ordinals[1:] <= ordinals[:-1]):
        raise ValueError("train view ordinals must be sorted, unique, and in range")

    view_index_sha = sha256_file(index_path)
    if view_index_sha != G1_TRAIN_VIEW_INDEX_SHA256:
        raise ValueError("G1 train view index SHA does not match the frozen trial input")
    if candidate is not None and candidate.get("train_view_index_sha256") != view_index_sha:
        raise ValueError("candidate and G1 train view index SHA differ")
    return {"root": root, "manifest": manifest, "manifest_sha256": manifest_sha,
            "paths": paths, "arrays": arrays, "docs": docs, "tokens": manifest["tokens"],
            "sha_sidecar": np.memmap(paths["general.doc_spans.sha256.bin"], mode="r", dtype="u1",
                                      shape=(docs, 32)),
            "ordinals": ordinals, "view_receipt": receipt,
            "view_index_sha256": view_index_sha,
            "view_receipt_sha256": sha256_file(view_receipt_path),
            "candidate": candidate, "candidate_sha256": candidate_sha,
            "heldout_hashes": set(heldout), "frozen8k_sha256": FROZEN8K_TOKENIZER_SHA256,
            "q16_sha256": expected_q16}


def _rank(ordinal: int, source_sha: str) -> bytes:
    return hashlib.sha256(TAG + struct.pack("<Q", ordinal) + bytes.fromhex(source_sha)).digest()


def _eligible_rows(data: dict[str, Any]) -> tuple[list[tuple[bytes, int, str]], dict[str, int]]:
    metadata = data["arrays"]["metadata"]
    eligible: list[tuple[bytes, int, str]] = []
    skipped = {"heldout_hit": 0, "holdout_flag": 0, "locked_eval_flag": 0,
               "persona_flag": 0, "near_dup_cluster": 0,
               "8k_round_trip": 0, "q16_round_trip": 0}
    for value in data["ordinals"]:
        ordinal = int(value)
        source_sha = bytes(data["sha_sidecar"][ordinal]).hex()
        if source_sha in data["heldout_hashes"]:
            skipped["heldout_hit"] += 1
            continue
        flag = int(metadata["holdout_flag"][ordinal])
        if flag & 1:
            skipped["holdout_flag"] += 1
            continue
        if flag & 2:
            skipped["locked_eval_flag"] += 1
            continue
        if flag & 4:
            skipped["persona_flag"] += 1
            continue
        if int(metadata["near_dup_cluster_id"][ordinal]) > 0:
            skipped["near_dup_cluster"] += 1
            continue
        eligible.append((_rank(ordinal, source_sha), ordinal, source_sha))
    eligible.sort(key=lambda row: (row[0], row[1]))
    return eligible, skipped


class _TokenShardWriter:
    """Stream selected documents directly to the export without retaining token IDs."""

    def __init__(self, output: Path):
        self.output = output
        self.hash_out = (output / "selected_doc_hashes.txt").open(
            "x", encoding="ascii", newline="\n")
        self.shards: list[dict[str, Any]] = []
        self.index = -1
        self.shard_tokens = 0
        self.total_tokens = 0
        self.stream = None
        self.digest = None

    def _open_shard(self) -> None:
        if self.stream is not None:
            self.stream.flush(); os.fsync(self.stream.fileno()); self.stream.close()
            self.shards.append({"filename": f"train_{self.index:04d}.bin",
                                "token_count": self.shard_tokens,
                                "cumulative_tokens": self.total_tokens,
                                "sha256": self.digest.hexdigest()})
        self.index += 1
        self.shard_tokens = 0
        self.digest = hashlib.sha256()
        self.stream = (self.output / f"train_{self.index:04d}.bin").open("xb")

    def write_document(self, ids: list[int], source_sha: str) -> tuple[int, int]:
        values = np.asarray(ids, dtype="<u2")
        if not values.size:
            raise ValueError("cannot export an empty token document")
        start = self.total_tokens
        offset = 0
        while offset < values.size:
            if self.stream is None or self.shard_tokens == SHARD_TOKENS:
                self._open_shard()
            take = min(values.size - offset, SHARD_TOKENS - self.shard_tokens)
            piece = values[offset:offset + take].tobytes()
            self.stream.write(piece); self.digest.update(piece)
            offset += take; self.shard_tokens += take; self.total_tokens += take
        self.hash_out.write(source_sha + "\n")
        return start, int(values.size)

    def finish(self) -> list[dict[str, Any]]:
        self.hash_out.flush(); os.fsync(self.hash_out.fileno()); self.hash_out.close()
        if self.stream is not None:
            self.stream.flush(); os.fsync(self.stream.fileno()); self.stream.close()
            self.shards.append({"filename": f"train_{self.index:04d}.bin",
                                "token_count": self.shard_tokens,
                                "cumulative_tokens": self.total_tokens,
                                "sha256": self.digest.hexdigest()})
        return self.shards

    def close(self) -> None:
        for stream in (self.hash_out, self.stream):
            if stream is not None and not stream.closed:
                stream.close()


def build_q16_export(root_path: Path, view_receipt_path: Path, candidate_path: Path,
                     frozen8k_path: Path, q16_path: Path, output_path: Path,
                     target_bytes: int = 900_000_000, q16_sha256: str | None = None) -> dict[str, Any]:
    if target_bytes <= 0:
        raise ValueError("target bytes must be positive")
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError(f"create-only output already exists: {output_path}")
    if not output_path.parent.is_dir() or output_path.parent.is_symlink():
        raise ValueError("output parent must already exist and may not be a symlink")
    data = _load_inputs(root_path, view_receipt_path, candidate_path, frozen8k_path,
                        q16_path, q16_sha256)
    tok8 = Tokenizer.from_file(str(frozen8k_path))
    tok16 = Tokenizer.from_file(str(q16_path))
    if tok8.get_vocab_size() != 8192 or tok16.get_vocab_size() != 16384:
        raise ValueError("tokenizer vocabulary size mismatch")
    if tok8.token_to_id("<|endoftext|>") != 0 or tok16.token_to_id("<|endoftext|>") != 0:
        raise ValueError("both tokenizers must use EOS id 0")

    eligible, skipped = _eligible_rows(data)
    source_tokens = np.memmap(data["paths"]["general.bin"], mode="r", dtype="<u2")
    temporary = Path(tempfile.mkdtemp(prefix=f".{output_path.name}.tmp.", dir=str(output_path.parent)))
    writer = None
    chosen: list[dict[str, Any]] = []
    total_bytes = 0
    try:
        writer = _TokenShardWriter(temporary)
        # Round-trip failures are omitted and counted; candidate/source hash mismatch is corruption.
        for _, ordinal, source_sha in eligible:
            if total_bytes >= target_bytes:
                break
            start = int(data["arrays"]["start"][ordinal])
            length = int(data["arrays"]["length"][ordinal])
            if length < 2 or int(source_tokens[start + length - 1]) != 0:
                raise ValueError(f"G1 document {ordinal} lacks EOS-0 termination")
            ids8 = [int(v) for v in source_tokens[start:start + length - 1]]
            text = tok8.decode(ids8, skip_special_tokens=False)
            raw = text.encode("utf-8", "strict")
            if hashlib.sha256(raw).hexdigest() != source_sha:
                raise ValueError(f"decoded source SHA mismatch at ordinal {ordinal}")
            if tok8.encode(text, add_special_tokens=False).ids != ids8:
                skipped["8k_round_trip"] += 1
                continue
            ids16 = tok16.encode(text, add_special_tokens=False).ids
            if not ids16 or max(ids16) >= 16384 or tok16.decode(ids16, skip_special_tokens=False) != text:
                skipped["q16_round_trip"] += 1
                continue
            if len(raw) > np.iinfo(np.uint32).max or len(ids16) > np.iinfo(np.uint32).max:
                raise ValueError(f"document {ordinal} exceeds uint32 per-document sidecar capacity")
            tokens = [*ids16, 0]
            train_start, train_length = writer.write_document(tokens, source_sha)
            chosen.append({"ordinal": ordinal, "source_sha256": source_sha,
                           "utf8_bytes": len(raw), "q16_tokens": len(ids16),
                           "train_start": train_start, "train_length": train_length})
            total_bytes += len(raw)
        if total_bytes < target_bytes:
            raise ValueError(
                f"eligible round-trip-safe documents provide {total_bytes} bytes; target is {target_bytes}")
        hashes = [row["source_sha256"] for row in chosen]
        if len(set(hashes)) != len(hashes):
            raise ValueError("selected source document hashes are not unique")
        shards = writer.finish()
        total_tokens = writer.total_tokens
        starts = []
        lengths = []
        utf8_bytes = []
        q16_tokens = []
        cumulative_bytes = []
        byte_cursor = 0
        for row in chosen:
            starts.append(row["train_start"]); lengths.append(row["train_length"])
            utf8_bytes.append(row["utf8_bytes"]); q16_tokens.append(row["q16_tokens"])
            byte_cursor += row["utf8_bytes"]
            cumulative_bytes.append(byte_cursor)
        np.save(temporary / "train.doc_spans.start.npy", np.asarray(starts, dtype="<i8"), allow_pickle=False)
        np.save(temporary / "train.doc_spans.length.npy", np.asarray(lengths, dtype="<i8"), allow_pickle=False)
        np.save(temporary / "doc_utf8_bytes.npy", np.asarray(utf8_bytes, dtype="<u4"), allow_pickle=False)
        np.save(temporary / "doc_q16_tokens.npy", np.asarray(q16_tokens, dtype="<u4"), allow_pickle=False)
        np.save(temporary / "doc_cumulative_bytes.npy", np.asarray(cumulative_bytes, dtype="<u8"), allow_pickle=False)
        prefix_offsets = {}
        cum = np.asarray(cumulative_bytes, dtype=np.uint64)
        for amount in PREFIX_BYTES:
            idx = int(np.searchsorted(cum, amount, side="left")) if len(cum) else len(cum)
            crossed = idx < len(cum)
            prefix_offsets[str(amount)] = {
                "target_bytes": amount,
                "actual_cumulative_bytes": int(cum[idx]) if crossed else None,
                "document_index": idx if crossed else None,
            }
        output_files = {}
        for path in sorted(temporary.iterdir()):
            if path.is_file() and path.name != "export_manifest.json":
                output_files[path.name] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
        manifest = {
            "schema": EXPORT_SCHEMA,
            "root": {"build_manifest_sha256": data["manifest_sha256"],
                     "view_receipt_sha256": data["view_receipt_sha256"],
                     "view_index_sha256": data["view_index_sha256"],
                     "candidate_sha256": data["candidate_sha256"]},
            "selection": {"algorithm": "sha256-tag-le-u64-source-doc-sha-ascending-v1",
                          "seed_tag": TAG.rstrip(b"\x00").decode("ascii"),
                          "target_bytes": target_bytes, "selected_bytes": total_bytes,
                          "selected_documents": len(chosen),
                          "document_order": "ascending selection key"},
            "tokenizer": {"sha256": data["q16_sha256"], "vocab_size": 16384, "dtype": "uint16"},
            "outputs": {"train": {"tokens": total_tokens, "documents": len(chosen),
                                   "bytes": total_tokens * 2}},
            "train_shards": shards,
            "training_sharding": {"tokens_per_shard": SHARD_TOKENS,
                                  "boundary_unit": "global token index",
                                  "document_spans": "global train token offsets; a document may cross a shard boundary"},
            "privacy": {"token_ids_only": True, "raw_document_text_included": False,
                        "urls_included": False, "per_document_metadata_included": False},
            "output_file_sha256": output_files,
            "sha256_scope": "All payload files; export_manifest.json is excluded from its own hash map.",
            "total_payload_bytes": sum(item["bytes"] for item in output_files.values()),
        }
        (temporary / "export_manifest.json").write_bytes(json_bytes(manifest))
        manifest_sha = sha256_file(temporary / "export_manifest.json")
        source_receipt = {
            "schema": SOURCE_RECEIPT_SCHEMA,
            "complete_actual_selected_training_mix": True,
            "includes_all_training_sources": True,
            "export_manifest_sha256": manifest_sha,
            "tokenizer_sha256": data["q16_sha256"],
            "root_manifest_sha256": data["manifest_sha256"],
            "selected_doc_hashes_file": "selected_doc_hashes.txt",
            "selected_doc_hashes_sha256": sha256_file(temporary / "selected_doc_hashes.txt"),
            "selected_document_count": len(hashes),
        }
        (temporary / "selected_training_source_receipt.json").write_bytes(json_bytes(source_receipt))
        selection_receipt = {
            "schema": SELECTION_SCHEMA,
            "documents_considered": int(len(data["ordinals"])),
            "eligible_before_tokenization": len(eligible),
            "selected_documents": len(chosen),
            "skipped": skipped,
            "selected_utf8_bytes": total_bytes,
            "selected_q16_tokens_excluding_eos": sum(row["q16_tokens"] for row in chosen),
            "selected_tokens_including_eos": total_tokens,
            "bytes_per_q16_token_excluding_eos": (total_bytes / sum(row["q16_tokens"] for row in chosen)
                                                   if chosen else None),
            "prefix_offsets": prefix_offsets,
            "toolchain": {"python": platform.python_version(), "numpy": np.__version__,
                          "tokenizers": tokenizers.__version__},
            "input_sha256": {"root_manifest": data["manifest_sha256"],
                             "train_view_receipt": data["view_receipt_sha256"],
                             "train_view_index": data["view_index_sha256"],
                             "candidate": data["candidate_sha256"],
                             "frozen8k_tokenizer": data["frozen8k_sha256"],
                             "q16_tokenizer": data["q16_sha256"]},
            "export_manifest_sha256": manifest_sha,
        }
        (temporary / "selection_receipt.json").write_bytes(json_bytes(selection_receipt))
        # Flush output files before the one-step publication rename.
        os.rename(temporary, output_path)
        return {"export_manifest_sha256": manifest_sha, **selection_receipt}
    except BaseException:
        if writer is not None:
            writer.close()
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--view-receipt", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--frozen8k-tokenizer", type=Path, required=True)
    parser.add_argument("--q16-tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--target-bytes", type=int, default=900_000_000)
    args = parser.parse_args()
    result = build_q16_export(args.root, args.view_receipt, args.candidate,
                              args.frozen8k_tokenizer, args.q16_tokenizer,
                              args.output, args.target_bytes)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
