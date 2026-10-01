#!/usr/bin/env python3
"""Download WikiText-103 raw and build one train-only byte-level BPE dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import urllib.request
import zipfile

import numpy as np
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
import tokenizers


DATASET_URL = "https://s3.amazonaws.com/research.metamind.io/wikitext/wikitext-103-raw-v1.zip"
DATASET_LICENSE = "CC BY-SA 3.0 (dataset card also lists GFDL)"
SPLITS = ("train", "valid", "test")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def acquire_archive(data_dir: Path) -> Path:
    archive = data_dir / "wikitext-103-raw-v1.zip"
    if not archive.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {DATASET_URL} -> {archive}", flush=True)
        urllib.request.urlretrieve(DATASET_URL, archive)
    return archive


def extract_archive(archive: Path, data_dir: Path) -> Path:
    source_dir = data_dir / "source"
    expected = source_dir / "wikitext-103-raw" / "wiki.train.raw"
    if expected.exists():
        return source_dir / "wikitext-103-raw"
    source_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zf:
        base = source_dir.resolve()
        for member in zf.infolist():
            target = (source_dir / PurePosixPath(member.filename)).resolve()
            if target != base and base not in target.parents:
                raise ValueError(f"unsafe path in dataset archive: {member.filename}")
        zf.extractall(source_dir)
    if not expected.exists():
        raise FileNotFoundError(f"expected raw WikiText file is missing: {expected}")
    return expected.parent


def make_tokenizer(train_path: Path, vocab_size: int) -> Tokenizer:
    byte_level = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    # Isolate line endings so chunked encoding is byte-identical to encoding a
    # full split, without allowing BPE merges to cross line boundaries.
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [pre_tokenizers.Split(pattern=r"\r?\n", behavior="isolated"), byte_level]
    )
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["<unk>"],
        initial_alphabet=byte_level.alphabet(),
    )
    tokenizer.train([str(train_path)], trainer)
    actual_vocab = tokenizer.get_vocab_size()
    if actual_vocab != vocab_size:
        raise ValueError(f"requested vocab {vocab_size}, tokenizer produced {actual_vocab}")
    return tokenizer


def _char_byte_prefix(text: str) -> np.ndarray:
    widths = np.fromiter(
        (len(char.encode("utf-8")) for char in text),
        dtype=np.uint32,
        count=len(text),
    )
    prefix = np.empty(len(text) + 1, dtype=np.uint32)
    prefix[0] = 0
    np.cumsum(widths, dtype=np.uint32, out=prefix[1:])
    return prefix


def encode_split(path: Path, tokenizer: Tokenizer, out_prefix: Path, chunk_lines: int) -> dict:
    ids_chunks: list[np.ndarray] = []
    byte_chunks: list[np.ndarray] = []
    raw_bytes = 0
    line_count = 0
    with path.open("r", encoding="utf-8", newline="") as handle:
        while True:
            lines = [line for _, line in zip(range(chunk_lines), handle)]
            if not lines:
                break
            encodings = tokenizer.encode_batch(lines, add_special_tokens=False)
            if len(encodings) != len(lines):
                raise RuntimeError("tokenizer returned an unexpected number of encodings")
            for line, encoding in zip(lines, encodings):
                if tokenizer.decode(encoding.ids) != line:
                    raise ValueError(f"byte-level tokenizer round-trip failed in {path}")
                raw_bytes += len(line.encode("utf-8"))
                line_count += 1
                offsets = np.asarray(encoding.offsets, dtype=np.uint32)
                if len(offsets) != len(encoding.ids):
                    raise RuntimeError("token IDs and alignment offsets differ in length")
                if len(offsets):
                    prefix = _char_byte_prefix(line)
                    token_bytes = prefix[offsets[:, 1]] - prefix[offsets[:, 0]]
                    if np.any(token_bytes == 0):
                        raise ValueError("a text token has an empty UTF-8 byte alignment")
                    if int(token_bytes.sum()) != len(line.encode("utf-8")):
                        raise ValueError("token offsets do not cover the raw line exactly")
                    ids_chunks.append(np.asarray(encoding.ids, dtype="<u2"))
                    byte_chunks.append(token_bytes.astype("<u2"))
                elif line:
                    raise ValueError("non-empty raw line encoded to zero tokens")

    if not ids_chunks:
        raise ValueError(f"split is empty: {path}")
    ids = np.concatenate(ids_chunks)
    byte_lengths = np.concatenate(byte_chunks)
    np.save(out_prefix.with_suffix(".ids.npy"), ids, allow_pickle=False)
    np.save(out_prefix.with_suffix(".byte_lengths.npy"), byte_lengths, allow_pickle=False)
    return {
        "raw_file": str(path),
        "raw_sha256": sha256(path),
        "raw_bytes": raw_bytes,
        "line_count": line_count,
        "token_count": int(len(ids)),
        "token_utf8_bytes": int(byte_lengths.sum()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path.home() / "Library/Caches/Tensor64/miniature/data",
    )
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--chunk-lines", type=int, default=2048)
    args = parser.parse_args()
    args.data_dir.mkdir(parents=True, exist_ok=True)
    archive = acquire_archive(args.data_dir)
    source = extract_archive(archive, args.data_dir)
    tokenizer_path = args.data_dir / f"wikitext103-byte-bpe-{args.vocab_size}.json"
    tokenizer = make_tokenizer(source / "wiki.train.raw", args.vocab_size)
    tokenizer.save(str(tokenizer_path))

    split_records = {}
    for split in SPLITS:
        raw_path = source / f"wiki.{split}.raw"
        split_records[split] = encode_split(
            raw_path,
            tokenizer,
            args.data_dir / f"wikitext103-{split}-{args.vocab_size}",
            args.chunk_lines,
        )
        print(
            f"{split}: {split_records[split]['token_count']:,} tokens, "
            f"{split_records[split]['raw_bytes']:,} UTF-8 bytes",
            flush=True,
        )

    manifest = {
        "dataset": "Salesforce/wikitext, wikitext-103-raw-v1",
        "dataset_url": DATASET_URL,
        "license": DATASET_LICENSE,
        "archive_sha256": sha256(archive),
        "tokenizer": str(tokenizer_path),
        "tokenizer_sha256": sha256(tokenizer_path),
        "tokenizers_version": tokenizers.__version__,
        "vocab_size": tokenizer.get_vocab_size(),
        "normalizer": None,
        "pre_tokenizer": "isolated CRLF/LF followed by ByteLevel(add_prefix_space=False)",
        "splits": split_records,
    }
    (args.data_dir / f"wikitext103-manifest-{args.vocab_size}.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
