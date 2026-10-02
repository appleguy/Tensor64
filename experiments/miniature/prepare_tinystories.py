#!/usr/bin/env python3
"""Tokenize pinned TinyStories Parquet data with Tensor64's fixed 8K tokenizer."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import urllib.request

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import tokenizers
from tokenizers import Tokenizer


DATASET = "roneneldan/TinyStories"
REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
LICENSE = "cdla-sharing-1.0 (dataset card metadata)"
BASE_URL = f"https://huggingface.co/datasets/{DATASET}/resolve/{REVISION}"
FILES = {
    "train": (
        (
            "train-00000-of-00004-2d5a1467fff1081b.parquet",
            "77cf780cebe52b6e83e3a2ac84bc56d8059363113e41d17a023f1d8b2ed0fc0b",
        ),
        (
            "train-00001-of-00004-5852b56a2bd28fd9.parquet",
            "e2f173a6dcc2b5895183e8ad376e115bd5c06764eb0cfc01ce1add156b2d017f",
        ),
        (
            "train-00002-of-00004-a26307300439e943.parquet",
            "cac73cd1a0973a7fccde022a5a5c78f8ba58ea6849541835c58e7c5fc747f2ef",
        ),
        (
            "train-00003-of-00004-d243063613e5a057.parquet",
            "862514ae75723ddd339337f1ef7617b88f82290dcddd57445e1d38d257ca7891",
        ),
    ),
    "valid": (
        (
            "validation-00000-of-00001-869c898b519ad725.parquet",
            "33406a6206554cfc279c29c11f4df51528af487aa1a602b075566fc83c49dcab",
        ),
    ),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def acquire(data_dir: Path) -> dict[str, list[Path]]:
    source_dir = data_dir / "source" / "roneneldan-TinyStories" / REVISION
    source_dir.mkdir(parents=True, exist_ok=True)
    acquired: dict[str, list[Path]] = {}
    for split, records in FILES.items():
        acquired[split] = []
        for filename, expected_hash in records:
            path = source_dir / filename
            if not path.exists():
                url = f"{BASE_URL}/data/{filename}?download=true"
                partial = path.with_suffix(path.suffix + ".part")
                print(f"Downloading {url} -> {path}", flush=True)
                request = urllib.request.Request(
                    url,
                    headers={"User-Agent": "Tensor64-miniature-experiment/1.0"},
                )
                with urllib.request.urlopen(request, timeout=120) as response, partial.open("wb") as out:
                    while block := response.read(1024 * 1024):
                        out.write(block)
                partial.replace(path)
            if sha256(path) != expected_hash:
                raise ValueError(f"SHA-256 mismatch for pinned source file: {path}")
            acquired[split].append(path)
    return acquired


def record_text(value: object) -> str:
    text = "" if value is None else str(value)
    return text if text.endswith("\n") else text + "\n"


def encode_split(
    paths: list[Path], tokenizer: Tokenizer, output_prefix: Path, batch_rows: int
) -> dict:
    id_chunks: list[np.ndarray] = []
    byte_chunks: list[np.ndarray] = []
    source_bytes = 0
    row_total = 0
    token_total = 0
    for path in paths:
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(columns=["text"], batch_size=batch_rows):
            texts = [record_text(value) for value in batch.column(0).to_pylist()]
            encodings = tokenizer.encode_batch(texts, add_special_tokens=False)
            for text, encoding in zip(texts, encodings):
                if tokenizer.decode(encoding.ids) != text:
                    raise ValueError("fixed byte-level tokenizer failed story round-trip")
                text_bytes = len(text.encode("utf-8"))
                token_bytes = sum(len(piece) for piece in encoding.tokens)
                if token_bytes != text_bytes:
                    raise ValueError("token byte lengths differ from story UTF-8 size")
                source_bytes += text_bytes
                row_total += 1
                token_total += len(encoding.ids)
            chunk_token_count = sum(len(encoding.ids) for encoding in encodings)
            id_chunks.append(
                np.fromiter(
                    (token for encoding in encodings for token in encoding.ids),
                    dtype="<u4",
                    count=chunk_token_count,
                )
            )
            byte_chunks.append(
                np.fromiter(
                    (len(piece) for encoding in encodings for piece in encoding.tokens),
                    dtype="<u4",
                    count=chunk_token_count,
                )
            )
            if row_total and row_total % 100_000 < len(texts):
                print(
                    f"{output_prefix.name}: {row_total:,} stories, {token_total:,} tokens",
                    flush=True,
                )

    if not id_chunks:
        raise ValueError(f"no records found for {output_prefix.name}")
    ids = np.concatenate(id_chunks)
    byte_lengths = np.concatenate(byte_chunks)
    if ids.size != byte_lengths.size or not ids.size:
        raise ValueError("token IDs and byte lengths have incompatible sizes")
    if int(ids.max()) >= tokenizer.get_vocab_size():
        raise ValueError("encoded token ID exceeds vocabulary size")

    ids_path = output_prefix.with_suffix(".ids.npy")
    bytes_path = output_prefix.with_suffix(".byte_lengths.npy")
    np.save(ids_path, ids, allow_pickle=False)
    np.save(bytes_path, byte_lengths, allow_pickle=False)
    return {
        "source_files": [
            {
                "path": path.name,
                "sha256": sha256(path),
                "rows": pq.ParquetFile(path).metadata.num_rows,
            }
            for path in paths
        ],
        "record_policy": "one LF terminator per story; story text otherwise unchanged",
        "row_count": row_total,
        "token_count": int(ids.size),
        "raw_utf8_bytes_after_record_policy": source_bytes,
        "token_utf8_bytes": int(byte_lengths.sum()),
        "ids_file": ids_path.name,
        "ids_sha256": sha256(ids_path),
        "byte_lengths_file": bytes_path.name,
        "byte_lengths_sha256": sha256(bytes_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wiki-data-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--batch-rows", type=int, default=256)
    parser.add_argument("--arrow-threads", type=int, default=4)
    args = parser.parse_args()
    if args.vocab_size < 1 or args.batch_rows < 1 or args.arrow_threads < 1:
        raise ValueError("vocabulary size, batch rows, and Arrow threads must be positive")

    data_dir = args.data_dir.expanduser().resolve()
    wiki_dir = args.wiki_data_dir.expanduser().resolve()
    if platform.system() == "Darwin" and not str(data_dir).startswith("/Volumes/NVM/"):
        raise ValueError("TinyStories outputs must be written under /Volumes/NVM")
    pa.set_cpu_count(args.arrow_threads)
    pa.set_io_thread_count(args.arrow_threads)
    data_dir.mkdir(parents=True, exist_ok=True)

    source_tokenizer = wiki_dir / f"wikitext103-byte-bpe-{args.vocab_size}.json"
    if not source_tokenizer.is_file():
        raise FileNotFoundError(source_tokenizer)
    tokenizer_hash = sha256(source_tokenizer)
    tokenizer_path = data_dir / f"tinystories-byte-bpe-{args.vocab_size}.json"
    if not tokenizer_path.exists():
        shutil.copy2(source_tokenizer, tokenizer_path)
    if sha256(tokenizer_path) != tokenizer_hash:
        raise ValueError("copied tokenizer hash differs from fixed WikiText tokenizer")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    if tokenizer.get_vocab_size() != args.vocab_size:
        raise ValueError("fixed tokenizer vocabulary size differs from the model")

    files = acquire(data_dir)
    splits = {}
    for split, paths in files.items():
        splits[split] = encode_split(
            paths,
            tokenizer,
            data_dir / f"tinystories-{split}-{args.vocab_size}",
            args.batch_rows,
        )
        print(
            f"{split}: {splits[split]['row_count']:,} stories, "
            f"{splits[split]['token_count']:,} tokens",
            flush=True,
        )

    manifest = {
        "dataset": DATASET,
        "dataset_revision": REVISION,
        "license": LICENSE,
        "tokenizer": tokenizer_path.name,
        "tokenizer_source": str(source_tokenizer),
        "tokenizer_sha256": tokenizer_hash,
        "tokenizers_version": tokenizers.__version__,
        "pyarrow_version": pa.__version__,
        "vocab_size": args.vocab_size,
        "normalizer": None,
        "pre_tokenizer": "fixed WikiText byte-level BPE, 8K vocabulary",
        "splits": splits,
    }
    manifest_path = data_dir / f"tinystories-manifest-{args.vocab_size}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
