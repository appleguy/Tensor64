#!/usr/bin/env python3
"""Decode a token-ids-only training export back to text shards for the containment scan (`go/contain`).

The Q16 head-screen export (`/Volumes/NVM/Tensor64-Data/q16_root_20261024/export`, schema t64-public-token-slice-export-v1)
holds the complete selected training mix as uint16 token shards plus global document spans. Every window the trainer can draw
lies inside it, so scanning the decoded documents against the public item sets scans the real training text. Output rows are
`{id, text}` JSONL in N shard files (the Go tool scans one reference file per worker), plus a receipt with the input hashes,
counts, output hashes and a re-encode round-trip check on a fixed sample (every 100th document).

The decoded text is private training data: write it to scratch outside the repository, never stage it.

usage: decode_training_text_v1.py --export DIR --tokenizer tokenizer.json --out-dir DIR [--shards 12]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

EOS_ID = 0
CHUNK_DOCS = 2000
ROUNDTRIP_EVERY = 100


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--export", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--shards", type=int, default=12)
    a = ap.parse_args()

    manifest = json.loads((a.export / "export_manifest.json").read_text())
    tok_sha = sha256_file(a.tokenizer)
    if tok_sha != manifest["tokenizer"]["sha256"]:
        print(f"tokenizer sha256 {tok_sha} != manifest {manifest['tokenizer']['sha256']}", file=sys.stderr)
        return 2
    parts = []
    for name, meta in manifest["output_file_sha256"].items():
        if name.startswith("train_") and name.endswith(".bin"):
            if sha256_file(a.export / name) != meta["sha256"]:
                print(f"{name}: sha256 differs from the manifest", file=sys.stderr)
                return 2
            parts.append(np.fromfile(a.export / name, dtype=np.uint16))
    tokens = np.concatenate(parts)
    starts = np.load(a.export / "train.doc_spans.start.npy")
    lengths = np.load(a.export / "train.doc_spans.length.npy")
    n_docs = int(manifest["outputs"]["train"]["documents"])
    if not (len(tokens) == manifest["outputs"]["train"]["tokens"] and len(starts) == len(lengths) == n_docs
            and int(lengths.sum()) == len(tokens) and int(starts[0]) == 0
            and np.array_equal(starts[1:], np.cumsum(lengths)[:-1])):
        print("token count or document spans do not match the manifest", file=sys.stderr)
        return 2

    tok = Tokenizer.from_file(str(a.tokenizer))
    a.out_dir.mkdir(parents=True, exist_ok=True)
    per_shard = -(-n_docs // a.shards)
    outs = [open(a.out_dir / f"q16_train_text_{i:02d}.jsonl", "w", encoding="utf-8") for i in range(a.shards)]
    text_bytes = 0
    empty = 0
    rt_checked = rt_mismatch = 0
    rt_examples = []
    try:
        for c0 in range(0, n_docs, CHUNK_DOCS):
            c1 = min(c0 + CHUNK_DOCS, n_docs)
            ids = []
            for i in range(c0, c1):
                d = tokens[int(starts[i]):int(starts[i]) + int(lengths[i])]
                if len(d) and int(d[-1]) == EOS_ID:
                    d = d[:-1]
                ids.append(d.astype(np.int64).tolist())
            texts = tok.decode_batch(ids, skip_special_tokens=False)
            for k, (i, t) in enumerate(zip(range(c0, c1), texts)):
                if not t:
                    empty += 1
                text_bytes += len(t.encode("utf-8"))
                outs[i // per_shard].write(json.dumps({"id": f"q16train-{i:06d}", "text": t}, ensure_ascii=False) + "\n")
                if i % ROUNDTRIP_EVERY == 0:
                    rt_checked += 1
                    if tok.encode(t).ids != ids[k]:
                        rt_mismatch += 1
                        if len(rt_examples) < 5:
                            rt_examples.append(i)
    finally:
        for f in outs:
            f.close()
    receipt = {
        "schema": "t64-decoded-training-text-receipt-v1",
        "export_manifest_sha256": sha256_file(a.export / "export_manifest.json"),
        "tokenizer_sha256": tok_sha,
        "documents": n_docs,
        "tokens_including_eos": int(len(tokens)),
        "decoded_utf8_bytes": text_bytes,
        "empty_documents": empty,
        "roundtrip": {"every": ROUNDTRIP_EVERY, "checked": rt_checked, "mismatched": rt_mismatch, "example_doc_indices": rt_examples},
        "shards": {p.name: sha256_file(p) for p in sorted(a.out_dir.glob("q16_train_text_*.jsonl"))},
    }
    (a.out_dir / "decode_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in receipt.items() if k != "shards"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
