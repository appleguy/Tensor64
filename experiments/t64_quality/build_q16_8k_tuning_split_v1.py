#!/usr/bin/env python3
"""Build the frozen-8K tuning split matching a Q16 tuning document selection."""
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
    from experiments.t64_quality import build_q16_8k_twin_export_v1 as twin_builder
    from experiments.t64_quality import build_q16_root_select_export_v1 as builder
except ModuleNotFoundError:  # direct script invocation
    import build_q16_8k_twin_export_v1 as twin_builder
    import build_q16_root_select_export_v1 as builder


TUNING_SCHEMA = "t64-frozen-8k-tuning-split-v1"
Q16_TUNING_SCHEMA = "t64-q16-tuning-split-v1"


def _read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected JSON object: {path.name}")
    return value


def _verify_q16_tuning(q16_tuning_dir: Path) -> tuple[dict[str, Any], str, list[str], np.ndarray]:
    if q16_tuning_dir.is_symlink() or not q16_tuning_dir.is_dir():
        raise ValueError("Q16 tuning directory must be a real directory")
    receipt_path = q16_tuning_dir / "tuning_receipt.json"
    receipt = _read_json(receipt_path)
    if receipt.get("schema") != Q16_TUNING_SCHEMA:
        raise ValueError("unsupported Q16 tuning receipt")
    output_hashes = receipt.get("output_file_sha256")
    if not isinstance(output_hashes, dict):
        raise ValueError("Q16 tuning receipt lacks output hashes")

    hashes_path = q16_tuning_dir / "tuning_doc_hashes.txt"
    bytes_path = q16_tuning_dir / "doc_utf8_bytes.npy"
    for path in (hashes_path, bytes_path):
        record = output_hashes.get(path.name)
        if (not isinstance(record, dict) or path.is_symlink() or not path.is_file() or
                builder.sha256_file(path) != record.get("sha256") or
                path.stat().st_size != record.get("bytes")):
            raise ValueError(f"Q16 tuning payload does not match receipt: {path.name}")

    hashes = twin_builder._read_hashes(hashes_path)
    byte_counts = np.load(bytes_path, mmap_mode="r", allow_pickle=False)
    if byte_counts.ndim != 1 or byte_counts.dtype != np.dtype("<u4") or len(byte_counts) != len(hashes):
        raise ValueError("Q16 tuning document byte array geometry mismatch")
    if len(hashes) != receipt.get("selected_documents"):
        raise ValueError("Q16 tuning hash count differs from receipt")
    if int(byte_counts.sum(dtype=np.uint64)) != receipt.get("selected_utf8_bytes"):
        raise ValueError("Q16 tuning byte counts differ from receipt")
    return receipt, builder.sha256_file(receipt_path), hashes, byte_counts


def build_tuning_split(q16_tuning_dir: Path, twin_export: Path, root_path: Path,
                       view_receipt_path: Path, frozen8k_path: Path,
                       output_path: Path) -> dict[str, Any]:
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError(f"create-only output already exists: {output_path}")
    if not output_path.parent.is_dir() or output_path.parent.is_symlink():
        raise ValueError("output parent must already exist and may not be a symlink")
    if twin_export.is_symlink() or not twin_export.is_dir():
        raise ValueError("frozen-8K twin export must be a real directory")

    q16_receipt, q16_receipt_sha, selected_hashes, q16_byte_counts = _verify_q16_tuning(q16_tuning_dir)
    manifest_path = twin_export / "export_manifest.json"
    twin_manifest = _read_json(manifest_path)
    twin_manifest_sha = builder.sha256_file(manifest_path)
    tokenizer_record = twin_manifest.get("tokenizer", {})
    if (twin_manifest.get("schema") != builder.EXPORT_SCHEMA or
            tokenizer_record.get("vocab_size") != 8192 or tokenizer_record.get("dtype") != "uint16"):
        raise ValueError("unsupported frozen-8K twin export manifest")
    twin_receipt_path = twin_export / "twin_receipt.json"
    twin_receipt = _read_json(twin_receipt_path)
    if (twin_receipt.get("schema") != twin_builder.TWIN_SCHEMA or
            twin_receipt.get("export_manifest_sha256") != twin_manifest_sha or
            twin_receipt.get("vocab_size") != 8192 or
            twin_receipt.get("selected_documents") != twin_manifest.get("selection", {}).get("selected_documents")):
        raise ValueError("frozen-8K twin receipt does not match export manifest")
    tokenizer_sha = twin_manifest.get("tokenizer", {}).get("sha256")
    if (not isinstance(tokenizer_sha, str) or len(tokenizer_sha) != 64 or
            twin_receipt.get("input_sha256", {}).get("frozen8k_tokenizer") != tokenizer_sha):
        raise ValueError("frozen-8K twin tokenizer binding is invalid")
    output_files = twin_manifest.get("output_file_sha256")
    if not isinstance(output_files, dict):
        raise ValueError("frozen-8K twin manifest lacks payload hashes")
    for name, record in output_files.items():
        path = twin_export / name
        if (not isinstance(record, dict) or path.is_symlink() or not path.is_file() or
                builder.sha256_file(path) != record.get("sha256") or path.stat().st_size != record.get("bytes")):
            raise ValueError(f"frozen-8K twin payload mismatch: {name}")
    twin_hash_path = twin_export / "selected_doc_hashes.txt"
    if (twin_receipt.get("selected_doc_hashes_sha256") != builder.sha256_file(twin_hash_path) or
            len(twin_builder._read_hashes(twin_hash_path)) != twin_manifest.get("selection", {}).get("selected_documents")):
        raise ValueError("frozen-8K twin selected document hashes do not match its receipt")

    data = builder._load_inputs(root_path, view_receipt_path, None, frozen8k_path, None)
    if (twin_manifest.get("root", {}).get("build_manifest_sha256") != data["manifest_sha256"] or
            twin_manifest.get("root", {}).get("view_receipt_sha256") != data["view_receipt_sha256"]):
        raise ValueError("frozen-8K twin and supplied G1 root/view receipt differ")
    if builder.sha256_file(frozen8k_path) != tokenizer_sha or data["frozen8k_sha256"] != tokenizer_sha:
        raise ValueError("frozen-8K tokenizer SHA differs from twin export")

    tok8 = Tokenizer.from_file(str(frozen8k_path))
    if tok8.get_vocab_size() != 8192 or tok8.token_to_id("<|endoftext|>") != 0:
        raise ValueError("frozen tokenizer must have vocabulary size 8192 and EOS id 0")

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
        raise ValueError(f"Q16 tuning document is missing from supplied G1 train view: {exc.args[0]}") from exc

    source_tokens = np.memmap(data["paths"]["general.bin"], mode="r", dtype="<u2")
    temporary = Path(tempfile.mkdtemp(prefix=f".{output_path.name}.tmp.", dir=str(output_path.parent)))
    try:
        byte_values: list[int] = []
        token_values: list[int] = []
        total_bytes = total_tokens = 0
        val_path = temporary / "val.bin"
        with val_path.open("xb") as val:
            for i, (source_hash, ordinal) in enumerate(zip(selected_hashes, ordinals)):
                start = int(data["arrays"]["start"][ordinal])
                length = int(data["arrays"]["length"][ordinal])
                if length < 2 or int(source_tokens[start + length - 1]) != 0:
                    raise ValueError(f"G1 document {ordinal} lacks EOS-0 termination")
                ids8 = np.asarray(source_tokens[start:start + length], dtype="<u2")
                if int(ids8.max()) >= 8192 or int(ids8[-1]) != 0:
                    raise ValueError(f"G1 document {ordinal} has an invalid frozen-8K token")
                text = tok8.decode([int(x) for x in ids8[:-1]], skip_special_tokens=False)
                raw = text.encode("utf-8", "strict")
                if (hashlib.sha256(raw).hexdigest() != source_hash or
                        len(raw) != int(q16_byte_counts[i]) or
                        tok8.encode(text, add_special_tokens=False).ids != [int(x) for x in ids8[:-1]]):
                    raise ValueError(f"frozen-8K tuning byte/hash/token check failed for document {i}")
                ids8.tofile(val)
                byte_values.append(len(raw))
                token_values.append(len(ids8) - 1)
                total_bytes += len(raw)
                total_tokens += len(ids8) - 1
            val.flush()
            os.fsync(val.fileno())

        if byte_values != [int(value) for value in q16_byte_counts]:
            raise ValueError("frozen-8K per-document UTF-8 bytes differ from Q16 tuning split")
        shutil.copyfile(q16_tuning_dir / "tuning_doc_hashes.txt", temporary / "tuning_doc_hashes.txt")
        np.save(temporary / "doc_utf8_bytes.npy", np.asarray(byte_values, dtype="<u4"), allow_pickle=False)
        np.save(temporary / "doc_tokens.npy", np.asarray(token_values, dtype="<u4"), allow_pickle=False)
        output_hashes = {path.name: {"bytes": path.stat().st_size, "sha256": builder.sha256_file(path)}
                         for path in sorted(temporary.iterdir()) if path.is_file()}
        receipt = {
            "schema": TUNING_SCHEMA,
            "selected_documents": len(selected_hashes),
            "selected_utf8_bytes": total_bytes,
            "selected_8k_tokens_excluding_eos": total_tokens,
            "selected_tokens_including_eos": int(sum(token_values) + len(token_values)),
            "bytes_per_8k_token": total_bytes / total_tokens if total_tokens else 0.0,
            "input_sha256": {"frozen8k_tokenizer": tokenizer_sha,
                             "root_manifest": data["manifest_sha256"],
                             "train_view_receipt": data["view_receipt_sha256"]},
            "train_export_manifest_sha256": twin_manifest_sha,
            "q16_tuning_receipt_sha256": q16_receipt_sha,
            "q16_tuning_selected_documents": q16_receipt["selected_documents"],
            "toolchain": {"python": platform.python_version(), "numpy": np.__version__,
                          "tokenizers": tokenizers.__version__},
            "output_file_sha256": output_hashes,
        }
        (temporary / "tuning_receipt.json").write_bytes(builder.json_bytes(receipt))
        os.rename(temporary, output_path)
        return receipt
    except BaseException:
        shutil.rmtree(temporary, ignore_errors=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("q16-tuning-dir", "twin-export", "root", "view-receipt",
                 "frozen8k-tokenizer", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    result = build_tuning_split(args.q16_tuning_dir, args.twin_export, args.root,
                                args.view_receipt, args.frozen8k_tokenizer, args.output)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
