#!/usr/bin/env python3
"""Build a token-only tuning split disjoint from Q16 train and heldout docs."""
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
except ModuleNotFoundError:
    import build_q16_root_select_export_v1 as builder


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False) + "\n").encode("ascii")


def _read_hashes(path: Path) -> set[str]:
    hashes = set()
    for line in path.read_text(encoding="ascii").splitlines():
        if len(line) != 64:
            raise ValueError(f"invalid document hash in {path.name}")
        try:
            bytes.fromhex(line)
        except ValueError as exc:
            raise ValueError(f"invalid document hash in {path.name}") from exc
        if line in hashes:
            raise ValueError(f"duplicate document hash in {path.name}")
        hashes.add(line)
    return hashes


def build_tuning_split(root_path: Path, view_receipt_path: Path, candidate_path: Path,
                       frozen8k_path: Path, q16_path: Path, train_export: Path,
                       output_path: Path, target_bytes: int = 4_000_000,
                       q16_sha256: str | None = None) -> dict[str, Any]:
    if target_bytes <= 0:
        raise ValueError("target bytes must be positive")
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError(f"create-only output already exists: {output_path}")
    if not output_path.parent.is_dir() or output_path.parent.is_symlink():
        raise ValueError("output parent must already exist and may not be a symlink")
    if train_export.is_symlink() or not train_export.is_dir():
        raise ValueError("invalid train export directory")
    manifest_path = train_export / "export_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_sha = builder.sha256_file(manifest_path)
    if manifest.get("schema") != builder.EXPORT_SCHEMA:
        raise ValueError("unsupported train export manifest")
    if manifest.get("tokenizer") != {"sha256": q16_sha256 or builder.Q16_TOKENIZER_SHA256,
                                     "vocab_size": 16384, "dtype": "uint16"}:
        raise ValueError("train export tokenizer mismatch")
    output_files = manifest.get("output_file_sha256")
    if not isinstance(output_files, dict) or "selected_doc_hashes.txt" not in output_files:
        raise ValueError("train export manifest lacks selected document hashes")
    hashes_path = train_export / "selected_doc_hashes.txt"
    expected = output_files["selected_doc_hashes.txt"].get("sha256")
    if builder.sha256_file(hashes_path) != expected:
        raise ValueError("train selected document hashes do not match export manifest")
    train_hashes = _read_hashes(hashes_path)

    data = builder._load_inputs(root_path, view_receipt_path, candidate_path,
                                frozen8k_path, q16_path, q16_sha256)
    tok8, tok16 = Tokenizer.from_file(str(frozen8k_path)), Tokenizer.from_file(str(q16_path))
    if tok8.get_vocab_size() != 8192 or tok16.get_vocab_size() != 16384:
        raise ValueError("tokenizer vocabulary size mismatch")
    if tok8.token_to_id("<|endoftext|>") != 0 or tok16.token_to_id("<|endoftext|>") != 0:
        raise ValueError("both tokenizers must use EOS id 0")

    eligible, skipped = builder._eligible_rows(data)
    skipped.update(train_export_hit=0, tuning_8k_round_trip=0, tuning_q16_round_trip=0)
    source_tokens = np.memmap(data["paths"]["general.bin"], mode="r", dtype="<u2")
    temp = Path(tempfile.mkdtemp(prefix=f".{output_path.name}.tmp.", dir=str(output_path.parent)))
    selected: list[tuple[str, int, int]] = []
    total_bytes = total_q16 = 0
    try:
        val_path = temp / "val.bin"
        with val_path.open("xb") as val:
            for _, ordinal, source_sha in eligible:
                if source_sha in train_hashes:
                    skipped["train_export_hit"] += 1
                    continue
                if total_bytes >= target_bytes:
                    break
                start, length = int(data["arrays"]["start"][ordinal]), int(data["arrays"]["length"][ordinal])
                if length < 2 or int(source_tokens[start + length - 1]) != 0:
                    raise ValueError(f"G1 document {ordinal} lacks EOS-0 termination")
                ids8 = [int(x) for x in source_tokens[start:start + length - 1]]
                text = tok8.decode(ids8, skip_special_tokens=False)
                raw = text.encode("utf-8", "strict")
                if hashlib.sha256(raw).hexdigest() != source_sha:
                    raise ValueError(f"decoded source SHA mismatch at ordinal {ordinal}")
                if tok8.encode(text, add_special_tokens=False).ids != ids8:
                    skipped["tuning_8k_round_trip"] += 1
                    continue
                ids16 = tok16.encode(text, add_special_tokens=False).ids
                if not ids16 or max(ids16) >= 16384 or tok16.decode(ids16, skip_special_tokens=False) != text:
                    skipped["tuning_q16_round_trip"] += 1
                    continue
                np.asarray([*ids16, 0], dtype="<u2").tofile(val)
                selected.append((source_sha, len(raw), len(ids16)))
                total_bytes += len(raw)
                total_q16 += len(ids16)
            val.flush(); os.fsync(val.fileno())
        if total_bytes < target_bytes:
            raise ValueError(f"eligible round-trip-safe tuning documents provide {total_bytes} bytes; target is {target_bytes}")
        if len({row[0] for row in selected}) != len(selected):
            raise ValueError("tuning source document hashes are not unique")
        (temp / "tuning_doc_hashes.txt").write_text("".join(row[0] + "\n" for row in selected), encoding="ascii")
        np.save(temp / "doc_utf8_bytes.npy", np.asarray([row[1] for row in selected], dtype="<u4"), allow_pickle=False)
        np.save(temp / "doc_q16_tokens.npy", np.asarray([row[2] for row in selected], dtype="<u4"), allow_pickle=False)
        payload = {p.name: {"bytes": p.stat().st_size, "sha256": builder.sha256_file(p)}
                   for p in sorted(temp.iterdir()) if p.is_file()}
        receipt = {
            "schema": "t64-q16-tuning-split-v1", "selected_documents": len(selected),
            "selected_utf8_bytes": total_bytes, "selected_q16_tokens_excluding_eos": total_q16,
            "selected_tokens_including_eos": int(sum(row[2] + 1 for row in selected)),
            "bytes_per_q16_token": total_bytes / total_q16,
            "target_bytes": target_bytes, "skipped": skipped,
            "input_sha256": {"root_manifest": data["manifest_sha256"], "train_view_receipt": data["view_receipt_sha256"],
                "train_view_index": data["view_index_sha256"], "candidate": data["candidate_sha256"],
                "frozen8k_tokenizer": data["frozen8k_sha256"], "q16_tokenizer": data["q16_sha256"]},
            "train_export_manifest_sha256": manifest_sha,
            "toolchain": {"python": platform.python_version(), "numpy": np.__version__, "tokenizers": tokenizers.__version__},
            "output_file_sha256": payload,
        }
        (temp / "tuning_receipt.json").write_bytes(_json_bytes(receipt))
        os.rename(temp, output_path)
        return receipt
    except BaseException:
        shutil.rmtree(temp, ignore_errors=True)
        raise


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "view-receipt", "candidate", "frozen8k-tokenizer", "q16-tokenizer", "train-export", "output"):
        ap.add_argument("--" + name, type=Path, required=True)
    ap.add_argument("--target-bytes", type=int, default=4_000_000)
    args = ap.parse_args()
    result = build_tuning_split(args.root, args.view_receipt, args.candidate, args.frozen8k_tokenizer,
                                args.q16_tokenizer, args.train_export, args.output, args.target_bytes)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
