#!/usr/bin/env python3
"""Build a bounded WikiText pilot corpus with the pinned Falcon 32K tokenizer."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import tokenizers
from tokenizers import Tokenizer


DATASET = "Salesforce/wikitext"
DATASET_CONFIG = "wikitext-103-raw-v1"
DATASET_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
SPLIT_FILES = {
    "train": (
        "train-00000-of-00002.parquet",
        "train-00001-of-00002.parquet",
    ),
    "valid": ("validation-00000-of-00001.parquet",),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def iter_rows(paths: list[Path], limit: int):
    seen = 0
    for path in paths:
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(columns=["text"], batch_size=1024):
            for value in batch.column(0).to_pylist():
                if seen >= limit:
                    return
                yield ("" if value is None else value) + "\n"
                seen += 1


def encode_split(
    *,
    paths: list[Path],
    tokenizer: Tokenizer,
    row_limit: int,
    output_path: Path,
) -> dict:
    chunks: list[np.ndarray] = []
    rows = 0
    utf8_bytes = 0
    for text in iter_rows(paths, row_limit):
        encoding = tokenizer.encode(text, add_special_tokens=False)
        if tokenizer.decode(encoding.ids, skip_special_tokens=False) != text:
            raise ValueError("Falcon tokenizer failed exact text round-trip")
        chunks.append(np.asarray(encoding.ids, dtype="<u2"))
        rows += 1
        utf8_bytes += len(text.encode("utf-8"))
    if rows != row_limit:
        raise ValueError(f"requested {row_limit} rows but source provided {rows}")
    token_ids = np.concatenate(chunks) if chunks else np.empty(0, dtype="<u2")
    if token_ids.size == 0:
        raise ValueError("pilot split contains no tokens")
    np.save(output_path, token_ids, allow_pickle=False)
    return {
        "row_limit": row_limit,
        "row_count": rows,
        "token_count": int(token_ids.size),
        "raw_utf8_bytes_after_record_policy": utf8_bytes,
        "ids_file": output_path.name,
        "ids_sha256": sha256(output_path),
        "source_files": [
            {
                "path": path.name,
                "sha256": sha256(path),
                "rows": pq.ParquetFile(path).metadata.num_rows,
            }
            for path in paths
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-rows", type=int, default=4096)
    parser.add_argument("--valid-rows", type=int, default=512)
    parser.add_argument(
        "--tokenizer-source",
        required=True,
        help="immutable source URL/revision description for the tokenizer",
    )
    args = parser.parse_args()
    if args.train_rows < 1 or args.valid_rows < 1:
        raise ValueError("row limits must be positive")

    source_dir = args.source_dir.expanduser().resolve()
    tokenizer_path = args.tokenizer.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    if tokenizer.get_vocab_size() != 32768:
        raise ValueError("F1/F2/F3 pilot requires the Falcon 32768-token vocabulary")

    split_records = {}
    limits = {"train": args.train_rows, "valid": args.valid_rows}
    for split, filenames in SPLIT_FILES.items():
        paths = [source_dir / name for name in filenames]
        missing = [path for path in paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(missing[0])
        split_records[split] = encode_split(
            paths=paths,
            tokenizer=tokenizer,
            row_limit=limits[split],
            output_path=output_dir / f"wikitext103-falcon-{split}.ids.npy",
        )

    manifest = {
        "artifact_kind": "tensor64_training_pilot_dataset",
        "dataset": DATASET,
        "dataset_config": DATASET_CONFIG,
        "dataset_revision": DATASET_REVISION,
        "record_policy": "first N source rows in canonical shard order; one LF appended per row",
        "tokenizer": tokenizer_path.name,
        "tokenizer_source": args.tokenizer_source,
        "tokenizer_sha256": sha256(tokenizer_path),
        "tokenizers_version": tokenizers.__version__,
        "vocab_size": tokenizer.get_vocab_size(),
        "splits": split_records,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "manifest": str(manifest_path),
        "manifest_sha256": sha256(manifest_path),
        "train_tokens": split_records["train"]["token_count"],
        "valid_tokens": split_records["valid"]["token_count"],
        "tokenizer_sha256": manifest["tokenizer_sha256"],
    }, sort_keys=True))


if __name__ == "__main__":
    main()
