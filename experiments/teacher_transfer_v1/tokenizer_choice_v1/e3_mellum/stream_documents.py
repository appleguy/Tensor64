"""Read and retokenize the original T64 quality uint16 document streams.

This is an input primitive, not a training job. Decoding is checked against the
original tokenizer: documents that do not round-trip are rejected. Split by
content hash before either arm sees text, so duplicates cannot cross splits.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

FAMILIES = ("fineweb", "tinystories", "instruct")


def documents(path: Path, tokenizer: Tokenizer, *, block_tokens: int = 1 << 20):
    """Yield UTF-8 text from EOS-delimited little-endian token shards.

    Never silently accept malformed documents or a truncated final document.
    The round-trip test also catches lossy byte decoding and special-token
    reinterpretation. The original writer appends one EOS to every document.
    """
    if block_tokens < 1:
        raise ValueError("block_tokens must be positive")
    eos = tokenizer.token_to_id("<|endoftext|>")
    if eos is None:
        raise ValueError("source tokenizer has no EOS")
    if path.stat().st_size % 2:
        raise ValueError(f"odd-sized uint16 shard: {path}")
    tokens = np.memmap(path, dtype="<u2", mode="r")
    start = 0
    for offset in range(0, len(tokens), block_tokens):
        block = tokens[offset:offset + block_tokens]
        for local in np.flatnonzero(block == eos):
            end = offset + int(local)
            ids = tokens[start:end].astype(np.int64).tolist()
            start = end + 1
            if not ids:
                continue
            text = tokenizer.decode(ids, skip_special_tokens=False)
            if tokenizer.encode(text, add_special_tokens=False).ids != ids:
                raise ValueError(f"non-round-tripping document at {path}:{end}")
            yield text
    if start != len(tokens):
        raise ValueError(f"unterminated final document in {path}")


def split_for(text: str, *, val_ppm: int = 30000, seed: int = 1996) -> str:
    """Assign identical UTF-8 documents to the same split in all sources."""
    if not 0 < val_ppm < 1_000_000:
        raise ValueError("val_ppm must be between 0 and 1000000")
    digest = hashlib.sha256(str(seed).encode() + b"\0" + text.encode("utf-8")).digest()
    return "val" if int.from_bytes(digest[:8], "big") % 1_000_000 < val_ppm else "train"


def paired(text: str, p16: Tokenizer, c16: Tokenizer):
    """Tokenize exactly the same text for both arms, with no added tokens."""
    raw = text.encode("utf-8")
    if not raw:
        raise ValueError("empty document")
    for tokenizer in (p16, c16):
        tokenizer.encode_special_tokens = True
    arms = tuple(t.encode(text, add_special_tokens=False).ids for t in (p16, c16))
    if not all(arms):
        raise ValueError("tokenizer produced no tokens")
    for tokenizer, ids in zip((p16, c16), arms):
        if tokenizer.decode(ids, skip_special_tokens=False) != text:
            raise ValueError("arm tokenizer cannot reconstruct the input bytes")
    return {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw),
            "p16": arms[0], "c16": arms[1]}


def paired_windows(text: str, p16: Tokenizer, c16: Tokenizer, seq_len: int = 256):
    """Build aligned document windows, retaining every content target.

    The two arms have identical document bytes and padded geometry, but their
    *real* token counts may differ. This primitive does not claim matched real
    tokens or solve update-boundary scheduling. 65535 denotes masked targets.
    """
    if not 1 <= seq_len <= 65535:
        raise ValueError("invalid sequence length")
    encoded = paired(text, p16, c16)
    for arm in ("p16", "c16"):
        if any(i < 9 or i >= 65535 for i in encoded[arm]):
            raise ValueError("content has a control or out-of-range token")
    counts = {arm: (len(encoded[arm]) + 1 + seq_len - 1) // seq_len
              for arm in ("p16", "c16")}
    aligned = max(counts.values())
    output = {}
    for arm in ("p16", "c16"):
        ids = [0, *encoded[arm], 1]
        x = np.full((aligned, seq_len), 3, dtype="<u2")
        y = np.full((aligned, seq_len), 65535, dtype="<u2")
        left = np.full((aligned, 2), 3, dtype="<u2")
        lengths = np.zeros(aligned, dtype="<u2")
        for index in range(counts[arm]):
            slot = index * aligned // counts[arm]
            start = index * seq_len
            stop = min(len(ids) - 1, start + seq_len)
            n = stop - start
            x[slot, :n] = ids[start:stop]
            y[slot, :n] = ids[start + 1:stop + 1]
            preceding = ids[max(0, start - 2):start]
            if preceding:
                left[slot, -len(preceding):] = preceding
            lengths[slot] = n
        output[arm] = {"x": x, "y": y, "left": left, "lengths": lengths,
                       "content_tokens": len(encoded[arm])}
    return {"sha256": encoded["sha256"], "bytes": encoded["bytes"],
            "windows": aligned, "arms": output}
