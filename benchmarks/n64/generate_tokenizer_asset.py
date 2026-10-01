#!/usr/bin/env python3
"""Pack this project's frozen byte-level BPE vocabulary for the N64 UI."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import struct


MAGIC = b"T64TOK1\0"
VERSION = 1
VOCAB_SIZE = 8192
HEADER = struct.Struct(">8sIIII32s")
RECORD = struct.Struct(">IH")


def bytelevel_decoder() -> dict[str, int]:
    byte_values = list(range(ord("!"), ord("~") + 1))
    byte_values += list(range(ord("¡"), ord("¬") + 1))
    byte_values += list(range(ord("®"), 256))
    codepoints = byte_values.copy()
    extra = 0
    for value in range(256):
        if value not in byte_values:
            byte_values.append(value)
            codepoints.append(256 + extra)
            extra += 1
    return {chr(codepoint): value for value, codepoint in zip(byte_values, codepoints)}


def build_asset(tokenizer_path: Path) -> bytes:
    tokenizer_bytes = tokenizer_path.read_bytes()
    tokenizer_hash = hashlib.sha256(tokenizer_bytes).digest()
    document = json.loads(tokenizer_bytes)
    model = document.get("model", {})
    if model.get("type") != "BPE":
        raise ValueError("expected a BPE tokenizer")
    decoder = document.get("decoder", {})
    if decoder.get("type") != "ByteLevel":
        raise ValueError("expected a ByteLevel decoder")

    vocab = model.get("vocab")
    if not isinstance(vocab, dict) or len(vocab) != VOCAB_SIZE:
        raise ValueError(f"expected exactly {VOCAB_SIZE} BPE vocabulary entries")
    by_id: list[str | None] = [None] * VOCAB_SIZE
    for token, token_id in vocab.items():
        if not isinstance(token_id, int) or not 0 <= token_id < VOCAB_SIZE:
            raise ValueError(f"vocabulary ID out of range for {token!r}: {token_id!r}")
        if by_id[token_id] is not None:
            raise ValueError(f"duplicate vocabulary ID {token_id}")
        by_id[token_id] = token
    if any(token is None for token in by_id):
        raise ValueError("vocabulary IDs are not contiguous from 0 to 8191")

    special_tokens = {
        item.get("content")
        for item in document.get("added_tokens", [])
        if item.get("special") is True
    }
    byte_decoder = bytelevel_decoder()
    pool = bytearray()
    records = bytearray()
    for token in by_id:
        assert token is not None
        if token in special_tokens:
            piece = token.encode("utf-8")
        else:
            try:
                piece = bytes(byte_decoder[character] for character in token)
            except KeyError as error:
                raise ValueError(
                    f"token {token!r} has a character outside the ByteLevel alphabet"
                ) from error
        if len(piece) > 0xFFFF or len(pool) > 0xFFFFFFFF:
            raise ValueError("tokenizer byte pool exceeds the N64 asset format")
        records.extend(RECORD.pack(len(pool), len(piece)))
        pool.extend(piece)

    header = HEADER.pack(
        MAGIC,
        VERSION,
        VOCAB_SIZE,
        len(records),
        len(pool),
        tokenizer_hash,
    )
    return header + records + pool


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    asset = build_asset(args.tokenizer)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(asset)
    print(f"wrote {len(asset)} bytes to {args.output}")


if __name__ == "__main__":
    main()
