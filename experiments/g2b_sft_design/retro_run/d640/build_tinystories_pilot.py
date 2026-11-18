"""Build bounded raw-story records from the fresh, pinned authors' release."""
import argparse
import hashlib
import heapq
import json
from pathlib import Path
import unicodedata

import pyarrow.parquet as pq

REV = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
SOURCES = {
    "train": ("train-00000-of-00004-2d5a1467fff1081b.parquet",
              "77cf780cebe52b6e83e3a2ac84bc56d8059363113e41d17a023f1d8b2ed0fc0b"),
    "validation": ("validation-00000-of-00001-869c898b519ad725.parquet",
                   "33406a6206554cfc279c29c11f4df51528af487aa1a602b075566fc83c49dcab"),
}


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def iter_stories(path):
    i = 0
    for batch in pq.ParquetFile(path).iter_batches(columns=["text"], batch_size=2048):
        for x in batch.column(0).to_pylist():
            if x is not None:
                # Length bounds are a screen, never a truncation.
                s = x.strip()
                if 160 <= len(s) <= 4096 and s.endswith((".", "!", "?", '"', "”")):
                    yield (digest(normalized(s)), i, s)
            i += 1


def filehash(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def build(root, out, train_count=2048, validation_count=96):
    paths = {k: root / f for k, (f, h) in SOURCES.items()}
    for k, (_, expected) in SOURCES.items():
        if filehash(paths[k]) != expected:
            raise ValueError(f"official LFS SHA mismatch for {k}")
    val_by_key = {}
    for key, i, text in iter_stories(paths["validation"]):
        val_by_key.setdefault(key, (key, i, text))
    duplicate_val = set()
    seen = set()

    def train_candidates():
        for row in iter_stories(paths["train"]):
            key = row[0]
            if key in val_by_key:
                duplicate_val.add(key)
                continue  # refuse either-side use of known cross-split overlap
            if key not in seen:
                seen.add(key)
                yield row

    train = heapq.nsmallest(train_count, train_candidates())
    validation = heapq.nsmallest(validation_count, (row for k, row in val_by_key.items() if k not in duplicate_val))
    if len(train) != train_count or len(validation) != validation_count:
        raise ValueError("pilot sample count short")
    out.mkdir(parents=True, exist_ok=False)
    rec = {"schema": "d640-story-pilot-input/v1", "dataset": "roneneldan/TinyStories",
           "revision": REV, "license_as_published": "CDLA-Sharing-1.0",
           "excluded_cross_split_normalized_keys": len(duplicate_val),
           "scope": "exact NFKC/casefold/whitespace overlap against eligible rows in train shard 0; no near-match or base-exposure clearance",
           "inputs": SOURCES, "outputs": {}}
    for k, rows in (("train", train), ("validation", validation)):
        path = out / (k + ".jsonl")
        with path.open("x", encoding="utf-8") as f:
            for _, i, text in rows:
                f.write(json.dumps(dict(record_id=digest(text), source_row=i, text=text), ensure_ascii=False) + "\n")
        rec["outputs"][k] = dict(documents=len(rows), sha256=filehash(path),
                                  source_shard=0, text_utf8_bytes=sum(len(r[2].encode()) for r in rows))
    (out / "manifest.json").write_text(json.dumps(rec, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    build(a.inputs, a.output)
