#!/usr/bin/env python3
"""Create a trainer data directory from verified Q16 train and tuning exports."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=True, allow_nan=False) + "\n").encode("ascii")


def stage(train_export: Path, tuning_dir: Path, output: Path, copy: bool = False) -> dict[str, Any]:
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"create-only output already exists: {output}")
    if not output.parent.is_dir() or output.parent.is_symlink():
        raise ValueError("output parent must already exist and may not be a symlink")
    if train_export.is_symlink() or not train_export.is_dir() or tuning_dir.is_symlink() or not tuning_dir.is_dir():
        raise ValueError("source directories must be real directories")
    manifest_path = train_export / "export_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "t64-public-token-slice-export-v1":
        raise ValueError("unsupported train export manifest")
    tokenizer = manifest.get("tokenizer", {})
    vocab_size = tokenizer.get("vocab_size")
    twin_path = train_export / "twin_receipt.json"
    is_8k_twin = vocab_size == 8192 and twin_path.is_file() and not twin_path.is_symlink()
    if vocab_size == 16384 and tokenizer.get("dtype") == "uint16":
        pass
    elif is_8k_twin and tokenizer.get("dtype") == "uint16":
        twin = json.loads(twin_path.read_text(encoding="utf-8"))
        hashes_path = train_export / "selected_doc_hashes.txt"
        if (twin.get("schema") != "t64-q16-frozen-8k-twin-v1" or
                twin.get("export_manifest_sha256") != _sha(manifest_path) or
                twin.get("vocab_size") != 8192 or twin.get("selected_doc_hashes_sha256") != _sha(hashes_path) or
                tokenizer.get("sha256") != twin.get("input_sha256", {}).get("frozen8k_tokenizer")):
            raise ValueError("8K twin receipt does not match train export")
    else:
        raise ValueError("train export must declare Q16 uint16 tokens or a verified frozen-8K twin")
    outputs = manifest.get("output_file_sha256")
    if not isinstance(outputs, dict):
        raise ValueError("train export manifest lacks output hashes")
    tuning_receipt_path = tuning_dir / "tuning_receipt.json"
    tuning = json.loads(tuning_receipt_path.read_text(encoding="utf-8"))
    if is_8k_twin:
        if (tuning.get("schema") != "t64-frozen-8k-tuning-split-v1" or
                tuning.get("input_sha256", {}).get("frozen8k_tokenizer") != tokenizer.get("sha256")):
            raise ValueError("8K twin requires a matching frozen-8K tuning receipt")
    elif tuning.get("schema") != "t64-q16-tuning-split-v1":
        raise ValueError("unsupported tuning receipt")
    if tuning.get("train_export_manifest_sha256") != _sha(manifest_path):
        raise ValueError("tuning split references a different train export manifest")
    tuning_tokenizer_sha = tuning.get("input_sha256", {}).get(
        "frozen8k_tokenizer" if is_8k_twin else "q16_tokenizer")
    if tuning_tokenizer_sha != tokenizer.get("sha256"):
        raise ValueError("tuning and train tokenizers differ")
    tuning_outputs = tuning.get("output_file_sha256")
    if not isinstance(tuning_outputs, dict) or "val.bin" not in tuning_outputs:
        raise ValueError("tuning receipt lacks val.bin hash")
    sources: dict[str, tuple[Path, str]] = {}
    for path in sorted(train_export.glob("train_*.bin"), key=lambda p: p.name):
        item = outputs.get(path.name)
        if not isinstance(item, dict) or _sha(path) != item.get("sha256") or path.stat().st_size != item.get("bytes"):
            raise ValueError(f"train shard does not match export manifest: {path.name}")
        if is_8k_twin:
            values = __import__("numpy").memmap(path, mode="r", dtype="<u2")
            if not len(values) or int(values.max()) >= 8192:
                raise ValueError(f"8K twin shard is empty or contains token outside vocabulary: {path.name}")
        sources[path.name] = (path, item["sha256"])
    if not sources:
        raise ValueError("train export contains no train shards")
    if {p.name for p in train_export.glob("train_*.bin")} != set(manifest.get("train_shards", [{}])[i].get("filename") for i in range(len(manifest.get("train_shards", [])))):
        raise ValueError("train shard set differs from manifest")
    sources["export_manifest.json"] = (manifest_path, _sha(manifest_path))
    val_path = tuning_dir / "val.bin"
    val_record = tuning_outputs["val.bin"]
    if _sha(val_path) != val_record.get("sha256") or val_path.stat().st_size != val_record.get("bytes"):
        raise ValueError("val.bin does not match tuning receipt")
    if val_path.stat().st_size % 2:
        raise ValueError("val.bin has odd byte size")
    values = __import__("numpy").memmap(val_path, mode="r", dtype="<u2")
    if not len(values) or int(values.max()) >= vocab_size:
        raise ValueError(f"val.bin is empty or contains token outside {vocab_size}-token vocabulary")
    sources["val.bin"] = (val_path, val_record["sha256"])

    temp = Path(tempfile.mkdtemp(prefix=f".{output.name}.tmp.", dir=str(output.parent)))
    try:
        for name, (source, digest) in sources.items():
            destination = temp / name
            if copy:
                shutil.copyfile(source, destination)
            else:
                destination.symlink_to(source.resolve())
            if _sha(destination) != digest:
                raise ValueError(f"staged file SHA mismatch: {name}")
        receipt = {"schema": "t64-q16-trainer-data-staging-v1", "mode": "copy" if copy else "symlink",
                   "train_export_dir": str(train_export.resolve()), "tuning_dir": str(tuning_dir.resolve()),
                   "tokenizer": tokenizer, "files": {name: {"sha256": digest} for name, (_, digest) in sorted(sources.items())}}
        (temp / "STAGING.json").write_bytes(_json_bytes(receipt))
        os.rename(temp, output)
        return receipt
    except BaseException:
        shutil.rmtree(temp, ignore_errors=True)
        raise


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train-export", type=Path, required=True)
    ap.add_argument("--tuning-dir", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--copy", action="store_true", help="copy payloads instead of creating symlinks")
    args = ap.parse_args()
    print(json.dumps(stage(args.train_export, args.tuning_dir, args.output, args.copy), sort_keys=True))


if __name__ == "__main__":
    main()
