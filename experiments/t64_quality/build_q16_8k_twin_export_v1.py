#!/usr/bin/env python3
"""Export frozen-8K token shards for the exact documents in a Q16 export."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import tokenizers
from tokenizers import Tokenizer

try:
    from experiments.t64_quality import build_q16_root_select_export_v1 as builder
except ModuleNotFoundError:  # direct script invocation
    import build_q16_root_select_export_v1 as builder


TWIN_SCHEMA = "t64-q16-frozen-8k-twin-v1"
SHARD_TOKENS = builder.SHARD_TOKENS


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path.name}")
    return value


def _read_hashes(path: Path) -> list[str]:
    values = path.read_text(encoding="ascii").splitlines()
    for value in values:
        if len(value) != 64:
            raise ValueError("Q16 selected hash file has an invalid entry")
        try:
            bytes.fromhex(value)
        except ValueError as exc:
            raise ValueError("Q16 selected hash file has an invalid entry") from exc
    if not values or len(set(values)) != len(values):
        raise ValueError("Q16 selected hashes must be nonempty and unique")
    return values


def _validate_q16_export(export: Path) -> tuple[dict[str, Any], str, list[str], np.ndarray, np.ndarray, np.ndarray]:
    if export.is_symlink() or not export.is_dir():
        raise ValueError("Q16 export must be a real directory")
    manifest_path = export / "export_manifest.json"
    manifest_sha = builder.sha256_file(manifest_path)
    selection = _read_json(export / "selection_receipt.json")
    source = _read_json(export / "selected_training_source_receipt.json")
    if (selection.get("schema") != builder.SELECTION_SCHEMA or
            source.get("schema") != builder.SOURCE_RECEIPT_SCHEMA or
            selection.get("export_manifest_sha256") != manifest_sha or
            source.get("export_manifest_sha256") != manifest_sha):
        raise ValueError("Q16 export manifest SHA does not match its receipts")
    manifest = _read_json(manifest_path)
    if manifest.get("schema") != builder.EXPORT_SCHEMA:
        raise ValueError("unsupported Q16 export manifest")
    tokenizer = manifest.get("tokenizer", {})
    if tokenizer.get("vocab_size") != 16384 or tokenizer.get("dtype") != "uint16":
        raise ValueError("source export must be a Q16 uint16 export")
    files = manifest.get("output_file_sha256")
    if not isinstance(files, dict):
        raise ValueError("Q16 export manifest lacks payload hashes")
    for name, record in files.items():
        path = export / name
        if (not isinstance(record, dict) or path.is_symlink() or not path.is_file() or
                builder.sha256_file(path) != record.get("sha256") or path.stat().st_size != record.get("bytes")):
            raise ValueError(f"Q16 export payload mismatch: {name}")
    hashes_path = export / "selected_doc_hashes.txt"
    hashes_sha = builder.sha256_file(hashes_path)
    if (files.get("selected_doc_hashes.txt", {}).get("sha256") != hashes_sha or
            source.get("selected_doc_hashes_sha256") != hashes_sha):
        raise ValueError("Q16 selected hash file does not match its manifest and receipt")
    hashes = _read_hashes(hashes_path)
    if (len(hashes) != manifest.get("outputs", {}).get("train", {}).get("documents") or
            len(hashes) != source.get("selected_document_count")):
        raise ValueError("Q16 selected hash count differs from export metadata")

    def load_array(name: str, dtype: str) -> np.ndarray:
        path = export / name
        record = files.get(name)
        if (not isinstance(record, dict) or builder.sha256_file(path) != record.get("sha256") or
                path.stat().st_size != record.get("bytes")):
            raise ValueError(f"Q16 export payload mismatch: {name}")
        array = np.load(path, mmap_mode="r", allow_pickle=False)
        if array.ndim != 1 or array.dtype != np.dtype(dtype) or len(array) != len(hashes):
            raise ValueError(f"Q16 document array geometry mismatch: {name}")
        return array

    starts = load_array("train.doc_spans.start.npy", "<i8")
    lengths = load_array("train.doc_spans.length.npy", "<i8")
    utf8_bytes = load_array("doc_utf8_bytes.npy", "<u4")
    train_tokens = int(manifest["outputs"]["train"]["tokens"])
    if (len(starts) and (int(starts[0]) != 0 or np.any(starts[1:] != starts[:-1] + lengths[:-1])) or
            (len(lengths) and int(starts[-1] + lengths[-1]) != train_tokens)):
        raise ValueError("Q16 train document spans are not contiguous")
    if np.any(lengths < 2):
        raise ValueError("Q16 export contains an invalid document span")
    return manifest, manifest_sha, hashes, starts, lengths, utf8_bytes


class _TwinShardWriter:
    def __init__(self, output: Path):
        self.output = output
        self.stream = None
        self.digest = None
        self.index = -1
        self.shard_tokens = 0
        self.total_tokens = 0
        self.shards: list[dict[str, Any]] = []
        self.hashes = (output / "selected_doc_hashes.txt").open("x", encoding="ascii", newline="\n")

    def _open_shard(self) -> None:
        if self.stream is not None:
            self.stream.flush(); os.fsync(self.stream.fileno()); self.stream.close()
            self.shards.append({"filename": f"train_{self.index:04d}.bin", "token_count": self.shard_tokens,
                                "cumulative_tokens": self.total_tokens, "sha256": self.digest.hexdigest()})
        self.index += 1
        self.shard_tokens = 0
        self.digest = hashlib.sha256()
        self.stream = (self.output / f"train_{self.index:04d}.bin").open("xb")

    def write(self, ids: np.ndarray, source_hash: str) -> tuple[int, int]:
        start = self.total_tokens
        offset = 0
        while offset < len(ids):
            if self.stream is None or self.shard_tokens == SHARD_TOKENS:
                self._open_shard()
            take = min(len(ids) - offset, SHARD_TOKENS - self.shard_tokens)
            data = ids[offset:offset + take].astype("<u2", copy=False).tobytes()
            self.stream.write(data); self.digest.update(data)
            self.shard_tokens += take; self.total_tokens += take; offset += take
        self.hashes.write(source_hash + "\n")
        return start, len(ids)

    def finish(self) -> list[dict[str, Any]]:
        self.hashes.flush(); os.fsync(self.hashes.fileno()); self.hashes.close()
        if self.stream is not None:
            self.stream.flush(); os.fsync(self.stream.fileno()); self.stream.close()
            self.shards.append({"filename": f"train_{self.index:04d}.bin", "token_count": self.shard_tokens,
                                "cumulative_tokens": self.total_tokens, "sha256": self.digest.hexdigest()})
        return self.shards

    def close(self) -> None:
        for stream in (self.hashes, self.stream):
            if stream is not None and not stream.closed:
                stream.close()


def build_twin_export(q16_export: Path, root_path: Path, view_receipt_path: Path,
                      frozen8k_path: Path, output_path: Path) -> dict[str, Any]:
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError(f"create-only output already exists: {output_path}")
    if not output_path.parent.is_dir() or output_path.parent.is_symlink():
        raise ValueError("output parent must already exist and may not be a symlink")
    q16_manifest, q16_manifest_sha, selected_hashes, q16_starts, q16_lengths, byte_counts = _validate_q16_export(q16_export)
    if q16_manifest.get("root", {}).get("view_receipt_sha256") != builder.sha256_file(view_receipt_path):
        raise ValueError("Q16 export and supplied G1 view receipt differ")
    data = builder._load_inputs(root_path, view_receipt_path, None, frozen8k_path, None)
    if data["manifest_sha256"] != q16_manifest.get("root", {}).get("build_manifest_sha256"):
        raise ValueError("Q16 export and supplied G1 root differ")
    tok8 = Tokenizer.from_file(str(frozen8k_path))
    if tok8.get_vocab_size() != 8192 or tok8.token_to_id("<|endoftext|>") != 0:
        raise ValueError("frozen tokenizer must have vocabulary size 8192 and EOS id 0")
    if builder.sha256_file(frozen8k_path) != data["frozen8k_sha256"]:
        raise ValueError("frozen tokenizer SHA mismatch")

    # Resolve ordered source hashes to the G1 document ordinals. This export version has
    # ordered hashes and train spans but no explicit ordinal sidecar.
    hash_to_ordinal: dict[str, int] = {}
    for ordinal in data["ordinals"]:
        index = int(ordinal)
        value = bytes(data["sha_sidecar"][index]).hex()
        if value in hash_to_ordinal:
            raise ValueError("G1 train view has duplicate document hashes")
        hash_to_ordinal[value] = index
    try:
        ordinals = [hash_to_ordinal[value] for value in selected_hashes]
    except KeyError as exc:
        raise ValueError(f"Q16 selected document is missing from supplied G1 train view: {exc.args[0]}") from exc

    source_tokens = np.memmap(data["paths"]["general.bin"], mode="r", dtype="<u2")
    temporary = Path(tempfile.mkdtemp(prefix=f".{output_path.name}.tmp.", dir=str(output_path.parent)))
    writer = None
    try:
        writer = _TwinShardWriter(temporary)
        starts: list[int] = []
        lengths: list[int] = []
        token_counts: list[int] = []
        byte_values: list[int] = []
        cumulative_bytes: list[int] = []
        byte_cursor = 0
        for i, (source_hash, ordinal) in enumerate(zip(selected_hashes, ordinals)):
            start = int(data["arrays"]["start"][ordinal])
            length = int(data["arrays"]["length"][ordinal])
            if length < 2 or int(source_tokens[start + length - 1]) != 0:
                raise ValueError(f"G1 document {ordinal} lacks EOS-0 termination")
            ids8 = np.asarray(source_tokens[start:start + length], dtype="<u2")
            if ids8.size and (int(ids8.max()) >= 8192 or int(ids8[-1]) != 0):
                raise ValueError(f"G1 document {ordinal} has an invalid frozen-8K token")
            text = tok8.decode([int(x) for x in ids8[:-1]], skip_special_tokens=False)
            raw = text.encode("utf-8", "strict")
            if (hashlib.sha256(raw).hexdigest() != source_hash or len(raw) != int(byte_counts[i]) or
                    tok8.encode(text, add_special_tokens=False).ids != [int(x) for x in ids8[:-1]]):
                raise ValueError(f"frozen-8K decode/encode byte or token check failed for selected document {i}")
            train_start, train_length = writer.write(ids8, source_hash)
            starts.append(train_start); lengths.append(train_length)
            token_counts.append(len(ids8) - 1); byte_values.append(len(raw))
            byte_cursor += len(raw); cumulative_bytes.append(byte_cursor)

        shards = writer.finish()
        np.save(temporary / "train.doc_spans.start.npy", np.asarray(starts, dtype="<i8"), allow_pickle=False)
        np.save(temporary / "train.doc_spans.length.npy", np.asarray(lengths, dtype="<i8"), allow_pickle=False)
        np.save(temporary / "doc_utf8_bytes.npy", np.asarray(byte_values, dtype="<u4"), allow_pickle=False)
        np.save(temporary / "doc_8k_tokens.npy", np.asarray(token_counts, dtype="<u4"), allow_pickle=False)
        np.save(temporary / "doc_cumulative_bytes.npy", np.asarray(cumulative_bytes, dtype="<u8"), allow_pickle=False)
        payload = {p.name: {"bytes": p.stat().st_size, "sha256": builder.sha256_file(p)}
                   for p in sorted(temporary.iterdir()) if p.is_file()}
        manifest = {
            "schema": builder.EXPORT_SCHEMA,
            "root": {"build_manifest_sha256": data["manifest_sha256"],
                     "view_receipt_sha256": data["view_receipt_sha256"],
                     "view_index_sha256": data["view_index_sha256"],
                     "q16_export_manifest_sha256": q16_manifest_sha},
            "selection": {"source_export_manifest_sha256": q16_manifest_sha,
                          "document_order": "Q16 selected_doc_hashes.txt order",
                          "selected_documents": len(selected_hashes), "selected_bytes": int(sum(byte_values))},
            "tokenizer": {"sha256": data["frozen8k_sha256"], "vocab_size": 8192, "dtype": "uint16"},
            "outputs": {"train": {"tokens": writer.total_tokens, "documents": len(selected_hashes),
                                   "bytes": writer.total_tokens * 2}},
            "train_shards": shards,
            "training_sharding": {"tokens_per_shard": SHARD_TOKENS, "boundary_unit": "global token index",
                                  "document_spans": "global train token offsets; a document may cross a shard boundary"},
            "privacy": {"token_ids_only": True, "raw_document_text_included": False,
                        "urls_included": False, "per_document_metadata_included": False},
            "output_file_sha256": payload,
            "sha256_scope": "Payload files except twin_receipt.json and export_manifest.json.",
            "total_payload_bytes": sum(row["bytes"] for row in payload.values()),
        }
        manifest_path = temporary / "export_manifest.json"
        manifest_path.write_bytes(builder.json_bytes(manifest))
        manifest_sha = builder.sha256_file(manifest_path)
        token_total = sum(token_counts)
        receipt = {
            "schema": TWIN_SCHEMA,
            "selected_documents": len(selected_hashes), "selected_tokens_including_eos": writer.total_tokens,
            "selected_tokens_excluding_eos": token_total, "selected_utf8_bytes": int(sum(byte_values)),
            "document_count": len(selected_hashes), "total_original_utf8_bytes": int(sum(byte_values)),
            "bytes_per_8k_token": (sum(byte_values) / token_total) if token_total else None,
            "vocab_size": 8192, "eos_id": 0,
            "document_arrays": {"utf8_bytes": "doc_utf8_bytes.npy", "8k_tokens_excluding_eos": "doc_8k_tokens.npy",
                                "train_start": "train.doc_spans.start.npy", "train_length": "train.doc_spans.length.npy",
                                "per_document_counts_are_ordered_like": "selected_doc_hashes.txt"},
            "document_array_sha256": {name: payload[name]["sha256"] for name in
                                       ("doc_utf8_bytes.npy", "doc_8k_tokens.npy",
                                        "train.doc_spans.start.npy", "train.doc_spans.length.npy")},
            "selected_doc_hashes_sha256": builder.sha256_file(temporary / "selected_doc_hashes.txt"),
            "input_sha256": {"q16_export_manifest": q16_manifest_sha,
                             "q16_selected_doc_hashes": builder.sha256_file(q16_export / "selected_doc_hashes.txt"),
                             "q16_doc_spans_start": builder.sha256_file(q16_export / "train.doc_spans.start.npy"),
                             "q16_doc_spans_length": builder.sha256_file(q16_export / "train.doc_spans.length.npy"),
                             "q16_doc_utf8_bytes": builder.sha256_file(q16_export / "doc_utf8_bytes.npy"),
                             "g1_root_manifest": data["manifest_sha256"],
                             "train_view_receipt": data["view_receipt_sha256"],
                             "train_view_index": data["view_index_sha256"],
                             "frozen8k_tokenizer": data["frozen8k_sha256"]},
            "export_manifest_sha256": manifest_sha,
            "toolchain": {"python": platform.python_version(), "numpy": np.__version__, "tokenizers": tokenizers.__version__},
        }
        (temporary / "twin_receipt.json").write_bytes(builder.json_bytes(receipt))
        os.rename(temporary, output_path)
        return receipt
    except BaseException:
        if writer is not None:
            writer.close()
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--q16-export", type=Path, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--view-receipt", type=Path, required=True)
    parser.add_argument("--frozen8k-tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build_twin_export(args.q16_export, args.root, args.view_receipt,
                                       args.frozen8k_tokenizer, args.output), sort_keys=True))


if __name__ == "__main__":
    main()
