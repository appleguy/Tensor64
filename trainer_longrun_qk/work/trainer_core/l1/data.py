"""Pack a bounded, explicitly research-only R1 pilot without recycling data."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

WEIGHTS = {"fineweb": 45, "dclm": 30, "cosmopedia": 18, "tinystories": 7}
TOKENIZER_SHA = "7f2324a941e383dbc766e852b9be4a3c178a5e1184935401d55bac2b916672f9"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rows(tokens, width=128):
    """Build input, target, segment, position, target mask. Reset on row/EOS."""
    n = (len(tokens) - 1) // width + 1
    pad = np.full(n * width + 1, -1, np.int32)
    pad[:len(tokens)] = tokens
    inp = pad[:-1].reshape(n, width)
    target = pad[1:].reshape(n, width)
    add = np.arange(width, dtype=np.int32)[None, :]
    start = np.zeros_like(inp, dtype=bool)
    start[:, 0] = True
    start[:, 1:] = inp[:, :-1] == 0
    position = add - np.maximum.accumulate(np.where(start, add, 0), axis=1)
    seg = np.where(inp >= 0, start.cumsum(axis=1) - 1, -1)
    valid = (inp > 0) & (target >= 0)
    return np.stack((inp.clip(0), target.clip(0), seg, np.where(inp >= 0, position, -1), valid), axis=1)


def build(source, tokenizer, dest, total):
    if digest(tokenizer) != TOKENIZER_SHA:
        raise ValueError("Pebble bytes differ")
    dest.mkdir()
    manifest = {
        "classification": "research only; inherited English deduped bins, no fresh family/rights audit",
        "split": "distinct EOS-delimited source ranges; tune is diagnostic only",
        "source_audit": "corpus-dedup-wrx-20261210.md",
        "tokenizer_sha256": TOKENIZER_SHA, "ranges": [],
    }
    for split, amount in (("train", total), ("tune", 262144)):
        parts = []
        shares = {}
        for name, weight in WEIGHTS.items():
            path = source / f"train-{name}.bin"
            tokens = np.memmap(path, dtype="<u2", mode="r")
            start = shares.get(name, 0) if split == "train" else endpoints[name]
            end = start + amount * weight // 100
            while tokens[end - 1] != 0:
                end += 1
            selected = tokens[start:end]
            if selected.max() >= 2048 or end <= start:
                raise ValueError(f"bad tokens in {path}")
            shares[name] = end
            manifest["ranges"].append({
                "split": split, "source": str(path), "start": start, "stop": end,
                "raw_sha256": hashlib.sha256(selected.tobytes()).hexdigest(),
            })
            parts.append(rows(selected))
        if split == "train":
            endpoints = shares
        # Shuffle whole packed rows only, preserving natural text within each row.
        packed = np.concatenate(parts)
        np.random.default_rng(73).shuffle(packed)
        path = dest / f"{split}.npy"
        np.save(path, packed, allow_pickle=False)
        manifest[split] = {
            "sha256": digest(path), "rows": len(packed),
            "live": int((packed[:, 2] >= 0).sum()), "targets": int(packed[:, 4].sum()),
            "targets_with_96_prior": int(((packed[:, 3] >= 96) & (packed[:, 4] > 0)).sum()),
        }
    (dest / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--tokens", type=int, default=8_400_000)
    a = p.parse_args()
    build(a.source, a.tokenizer, a.dest, a.tokens)


if __name__ == "__main__":
    main()
