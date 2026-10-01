#!/usr/bin/env python3
"""Download pinned WikiText-103 Parquet shards and build a train-only BPE."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers
import tokenizers


DATASET = "Salesforce/wikitext"
DATASET_CONFIG = "wikitext-103-raw-v1"
DATASET_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
DATASET_LICENSE = "CC BY-SA 3.0 (dataset card also lists GFDL)"
DATASET_BASE_URL = (
    "https://huggingface.co/datasets/Salesforce/wikitext/resolve/"
    f"{DATASET_REVISION}/{DATASET_CONFIG}"
)
SPLIT_FILES = {
    "train": (
        "train-00000-of-00002.parquet",
        "train-00001-of-00002.parquet",
    ),
    "valid": ("validation-00000-of-00001.parquet",),
    "test": ("test-00000-of-00001.parquet",),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def acquire_parquet(data_dir: Path) -> dict[str, list[Path]]:
    source_dir = data_dir / "source" / DATASET.replace("/", "-") / DATASET_REVISION
    source_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, list[Path]] = {}
    for split, filenames in SPLIT_FILES.items():
        result[split] = []
        for filename in filenames:
            path = source_dir / filename
            if not path.exists():
                url = f"{DATASET_BASE_URL}/{filename}?download=true"
                partial = path.with_suffix(path.suffix + ".part")
                print(f"Downloading {url} -> {path}", flush=True)
                request = urllib.request.Request(
                    url,
                    headers={"User-Agent": "Tensor64-miniature-experiment/1.0"},
                )
                with urllib.request.urlopen(request) as response, partial.open("wb") as out:
                    while block := response.read(1024 * 1024):
                        out.write(block)
                partial.replace(path)
            result[split].append(path)
    return result


def row_count(paths: list[Path]) -> int:
    return sum(pq.ParquetFile(path).metadata.num_rows for path in paths)


def iter_text_rows(paths: list[Path], batch_rows: int):
    """Yield each dataset row with one explicit LF record terminator."""
    for path in paths:
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(columns=["text"], batch_size=batch_rows):
            for value in batch.column(0).to_pylist():
                text = "" if value is None else value
                yield text + "\n"


def iter_text_batches(paths: list[Path], batch_rows: int):
    rows: list[str] = []
    for text in iter_text_rows(paths, batch_rows):
        rows.append(text)
        if len(rows) == batch_rows:
            yield rows
            rows = []
    if rows:
        yield rows


def make_tokenizer(train_paths: list[Path], vocab_size: int, batch_rows: int) -> Tokenizer:
    byte_level = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    # Keep each LF delimiter isolated so merges never cross source-row boundaries.
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [pre_tokenizers.Split(Regex(r"\r?\n"), behavior="isolated"), byte_level]
    )
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["<unk>"],
        initial_alphabet=byte_level.alphabet(),
    )
    tokenizer.train_from_iterator(
        iter_text_rows(train_paths, batch_rows),
        trainer=trainer,
        length=row_count(train_paths),
    )
    actual_vocab = tokenizer.get_vocab_size()
    if actual_vocab != vocab_size:
        raise ValueError(f"requested vocab {vocab_size}, tokenizer produced {actual_vocab}")
    return tokenizer


def encode_split(
    paths: list[Path], tokenizer: Tokenizer, out_prefix: Path, batch_rows: int
) -> dict:
    ids_chunks: list[np.ndarray] = []
    byte_chunks: list[np.ndarray] = []
    raw_bytes = 0
    row_total = 0
    for texts in iter_text_batches(paths, batch_rows):
        encodings = tokenizer.encode_batch(texts, add_special_tokens=False)
        if len(encodings) != len(texts):
            raise RuntimeError("tokenizer returned an unexpected number of encodings")
        for text, encoding in zip(texts, encodings):
            source_bytes = len(text.encode("utf-8"))
            if tokenizer.decode(encoding.ids) != text:
                raise ValueError("byte-level tokenizer failed exact UTF-8 text round-trip")
            # ByteLevel token strings are composed of one mapped character per input byte.
            token_bytes = np.fromiter(
                (len(token) for token in encoding.tokens), dtype="<u4", count=len(encoding.ids)
            )
            if int(token_bytes.sum()) != source_bytes:
                raise ValueError(
                    "ByteLevel token byte lengths do not sum to the source row's UTF-8 size"
                )
            ids_chunks.append(np.asarray(encoding.ids, dtype="<u4"))
            byte_chunks.append(token_bytes)
            raw_bytes += source_bytes
            row_total += 1

    if not ids_chunks:
        raise ValueError("split contains no text rows")
    ids = np.concatenate(ids_chunks)
    byte_lengths = np.concatenate(byte_chunks)
    if int(ids.max()) >= tokenizer.get_vocab_size():
        raise ValueError("encoded token ID exceeds the tokenizer vocabulary")
    ids_path = out_prefix.with_suffix(".ids.npy")
    byte_path = out_prefix.with_suffix(".byte_lengths.npy")
    np.save(ids_path, ids, allow_pickle=False)
    np.save(byte_path, byte_lengths, allow_pickle=False)
    return {
        "source_files": [
            {"path": path.name, "sha256": sha256(path), "rows": pq.ParquetFile(path).metadata.num_rows}
            for path in paths
        ],
        "record_policy": "one LF appended to each Parquet text row",
        "raw_utf8_bytes_after_record_policy": raw_bytes,
        "row_count": row_total,
        "token_count": int(len(ids)),
        "token_utf8_bytes": int(byte_lengths.sum()),
        "ids_file": ids_path.name,
        "ids_sha256": sha256(ids_path),
        "byte_lengths_file": byte_path.name,
        "byte_lengths_sha256": sha256(byte_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path.home() / "Library/Caches/Tensor64/miniature/data",
    )
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--batch-rows", type=int, default=2048)
    args = parser.parse_args()
    if args.vocab_size > np.iinfo(np.uint16).max + 1:
        raise ValueError("this experiment stores token IDs as unsigned 16-bit integers")
    if args.batch_rows < 1:
        raise ValueError("batch-rows must be positive")
    args.data_dir.mkdir(parents=True, exist_ok=True)
    files = acquire_parquet(args.data_dir)
    tokenizer_path = args.data_dir / f"wikitext103-byte-bpe-{args.vocab_size}.json"
    tokenizer = make_tokenizer(files["train"], args.vocab_size, args.batch_rows)
    tokenizer.save(str(tokenizer_path))

    split_records = {}
    for split, paths in files.items():
        split_records[split] = encode_split(
            paths,
            tokenizer,
            args.data_dir / f"wikitext103-{split}-{args.vocab_size}",
            args.batch_rows,
        )
        print(
            f"{split}: {split_records[split]['token_count']:,} tokens, "
            f"{split_records[split]['raw_utf8_bytes_after_record_policy']:,} UTF-8 bytes",
            flush=True,
        )

    manifest = {
        "dataset": DATASET,
        "dataset_config": DATASET_CONFIG,
        "dataset_revision": DATASET_REVISION,
        "license": DATASET_LICENSE,
        "tokenizer": tokenizer_path.name,
        "tokenizer_sha256": sha256(tokenizer_path),
        "tokenizers_version": tokenizers.__version__,
        "pyarrow_version": pa.__version__,
        "vocab_size": tokenizer.get_vocab_size(),
        "normalizer": None,
        "pre_tokenizer": "isolated CRLF/LF followed by ByteLevel(add_prefix_space=False)",
        "splits": split_records,
    }
    manifest_path = args.data_dir / f"wikitext103-manifest-{args.vocab_size}.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
