#!/usr/bin/env python3
"""Build the demo text assets a Pebble guest reads from its ROM filesystem.

Two files, both big-endian, matching benchmarks/n64/pebble25_demo/main.c:

  prompts.bin  'PBP1', u32 count, then per prompt
               u32 n_ids, u32 label_len, u16 ids[n_ids], label bytes,
               each run padded to 4 bytes
  vocab.bin    'PBV1', u32 count, then per id
               u32 len, bytes[len] padded to 4 bytes

The vocabulary strings are what the guest can print on a 320x24 character band:
byte-level BPE pieces that are not printable ASCII become spaces (or vanish when
empty), so the on-screen text is a faithful-looking but sanitised rendering. The
authoritative token ids are in prompts.bin and in the ROM's own USB log.

HOST tooling: it writes inputs for a physical run, it is not evidence itself.
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

sys.path.insert(0, "/Volumes/NVM/AI_Agent_Runtime/web-runs/t64-pebble-realckpt-20261124")
from pebble_tokenizer import PebbleTokenizer  # noqa: E402

# Chosen after previewing greedy continuations on the W6 pack (host); each one
# produced a distinct, mostly coherent sentence so the demo shows the model
# rather than a loop. Order alternates narrative and answer-style prompts.
DEFAULT_PROMPTS = [
    "Once upon a time there was a small",
    "The little robot looked up at the stars and",
    "She opened the door and saw",
    "My favorite thing about summer is",
    "The old lighthouse keeper",
]

PAD4 = lambda n: (n + 3) & ~3  # noqa: E731


def token_bytes(tk: PebbleTokenizer, tid: int) -> bytes:
    """Raw byte-level bytes of one token, without UTF-8 decoding.

    A single byte-level BPE piece is often a partial UTF-8 sequence, so the
    tokenizer's own decode() (strict UTF-8) cannot be used per token.
    """
    unmap = {v: k for k, v in tk.byte_map.items()}
    symbol = tk.inv.get(tid, "")
    if symbol in tk.special:
        return symbol.encode("utf-8")
    out = bytearray()
    for ch in symbol:
        out.append(unmap.get(ch, 0x3F))
    return bytes(out)


def sanitise(raw: bytes) -> str:
    """Printable ASCII only; control and non-ASCII bytes become spaces."""
    text = "".join(chr(b) if 0x20 <= b <= 0x7E else " " for b in raw)
    return text if text.strip() else ""


def build_vocab(tk: PebbleTokenizer, count: int) -> bytes:
    blob = bytearray(struct.pack(">II", 0x50425631, count))
    for i in range(count):
        raw = sanitise(token_bytes(tk, i)).encode("ascii")
        blob += struct.pack(">I", len(raw)) + raw + b"\0" * (PAD4(len(raw)) - len(raw))
    return bytes(blob)


def build_prompts(tk: PebbleTokenizer, texts: list[str]) -> tuple[bytes, list[dict]]:
    blob = bytearray(struct.pack(">II", 0x50425031, len(texts)))
    rows = []
    for text in texts:
        ids = tk.encode(text)
        label = text.encode("ascii", "replace")
        raw = b"".join(struct.pack(">H", i) for i in ids)
        blob += struct.pack(">II", len(ids), len(label))
        blob += raw + b"\0" * (PAD4(len(raw)) - len(raw))
        blob += label + b"\0" * (PAD4(len(label)) - len(label))
        rows.append({"text": text, "n_ids": len(ids), "ids": ids,
                     "round_trip": tk.decode(ids)})
    return bytes(blob), rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True, help="output directory")
    ap.add_argument("--prompt", action="append", default=None,
                    help="prompt text (repeatable); defaults to the demo set")
    ap.add_argument("--tokenizer", type=Path, default=None)
    args = ap.parse_args()

    tk = PebbleTokenizer(args.tokenizer) if args.tokenizer else PebbleTokenizer()
    texts = args.prompt if args.prompt else DEFAULT_PROMPTS
    vocab = build_vocab(tk, len(tk.inv))
    prompts, rows = build_prompts(tk, texts)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "vocab.bin").write_bytes(vocab)
    (args.out / "prompts.bin").write_bytes(prompts)
    manifest = {
        "prompts_bytes": len(prompts),
        "vocab_bytes": len(vocab),
        "vocab_count": len(tk.inv),
        "prompts": rows,
    }
    (args.out / "assets.json").write_text(json.dumps(manifest, indent=1) + "\n")
    for row in rows:
        print(f"{row['n_ids']:3d} ids  {row['text']!r}")
        print(f"        round-trip {row['round_trip']!r}")
    print(f"vocab.bin   {len(vocab):,} B")
    print(f"prompts.bin {len(prompts):,} B")
    return 0


if __name__ == "__main__":
    sys.exit(main())
