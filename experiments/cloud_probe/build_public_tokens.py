#!/usr/bin/env python3
"""Build exact-size FineWeb-Edu sample token memmaps from HF's public rows API.

Only public text is fetched. Total response text is capped at 200 MB. Training
and validation use disjoint, fixed row ranges in sample-10BT.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.parse
import urllib.request
import urllib.error
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

DATASET = "HuggingFaceFW/fineweb-edu"
CONFIG = "sample-10BT"
SPLIT = "train"
API = "https://datasets-server.huggingface.co/rows"
TRAIN_START = 0
VAL_START = 9_000_000
MAX_TEXT_BYTES = 200_000_000
TRAIN_TOKENS = 100 * 64 * 256 * 8
VAL_TOKENS = 1_048_576
_LAST_FETCH = 0.0


def fetch_rows(offset: int, length: int = 100) -> tuple[list[str], int]:
    global _LAST_FETCH
    wait = 1.0 - (time.monotonic() - _LAST_FETCH)
    if wait > 0:
        time.sleep(wait)
    query = urllib.parse.urlencode({"dataset": DATASET, "config": CONFIG,
                                    "split": SPLIT, "offset": offset,
                                    "length": length})
    req = urllib.request.Request(f"{API}?{query}", headers={"User-Agent": "Tensor64-cloud-probe/1.0"})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=60) as response:
                body = response.read()
            _LAST_FETCH = time.monotonic()
            break
        except urllib.error.HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504) or attempt == 5:
                raise
            delay = float(exc.headers.get("Retry-After", min(60, 2 ** (attempt + 1))))
            time.sleep(delay)
    payload = json.loads(body)
    return [row["row"]["text"] for row in payload["rows"]], len(body)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build(tokenizer_path: Path, out_dir: Path) -> dict:
    tok_path = tokenizer_path / "tokenizer.json" if tokenizer_path.is_dir() else tokenizer_path
    tokenizer = Tokenizer.from_file(str(tok_path))
    eos_id = tokenizer.token_to_id("<|endoftext|>")
    if eos_id is None:
        raise RuntimeError("frozen tokenizer lacks <|endoftext|>")
    out_dir.mkdir(parents=True, exist_ok=True)
    downloaded = 0
    ranges: dict[str, list[int]] = {}

    def make_file(name: str, start: int, count: int) -> Path:
        nonlocal downloaded
        target = out_dir / f"{name}.bin"
        mm = np.memmap(target, mode="w+", dtype=np.uint16, shape=(count,))
        written = 0
        offset = start
        first = None
        last = None
        while written < count:
            rows, nbytes = fetch_rows(offset)
            downloaded += nbytes
            if downloaded > MAX_TEXT_BYTES:
                raise RuntimeError("public text response cap (200 MB) exceeded")
            if not rows:
                raise RuntimeError(f"HF rows ended before {name} reached {count:,} tokens")
            first = offset if first is None else first
            last = offset + len(rows) - 1
            for text in rows:
                ids = tokenizer.encode(text).ids
                ids.append(eos_id)
                take = min(count - written, len(ids))
                if take:
                    mm[written:written + take] = ids[:take]
                    written += take
                if written == count:
                    break
            offset += len(rows)
        mm.flush()
        del mm
        ranges[name] = [first, last]
        return target

    train = make_file("train_fineweb", TRAIN_START, TRAIN_TOKENS)
    val = make_file("val_fineweb", VAL_START, VAL_TOKENS)
    result = {
        "dataset": DATASET, "config": CONFIG, "split": SPLIT,
        "source_url": "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu",
        "rows_api": API, "row_ranges_inclusive": ranges,
        "license": "ODC-By v1.0 (dataset card)",
        "data_text_response_bytes": downloaded,
        "tokenizer_sha256": sha256(tok_path), "eos_id": int(eos_id),
        "train_tokens": TRAIN_TOKENS, "val_tokens": VAL_TOKENS,
        "train_sha256": sha256(train), "val_sha256": sha256(val),
        "dtype": "uint16", "max_token_id": int(max(np.memmap(p, dtype=np.uint16, mode="r").max() for p in (train, val))),
    }
    (out_dir / "token_manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    print(json.dumps(build(args.tokenizer, args.out_dir), indent=2))


if __name__ == "__main__":
    main()
