#!/usr/bin/env python3
"""Emit the independent FP32 C2K export trace on CPU, one (pos, in, id) per line."""
from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.export_cdb3_x5v6_v1 import HostDecoder  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    raw = args.prompts.read_bytes()
    if len(raw) < 22 or (len(raw) - 20) % 2:
        parser.error("truncated T64PRM01 prompt")
    n = (len(raw) - 20) // 2
    if struct.unpack_from(">8sIII", raw) != (b"T64PRM01", 1, 1, n) or n > 65:
        parser.error("expected one T64PRM01 prompt with 1–65 IDs")
    ids = struct.unpack_from(f">{n}H", raw, 20)
    if max(ids) >= 2048 or args.threads < 1:
        parser.error("invalid C2K prompt ID or thread count")
    torch.set_num_threads(args.threads)
    model = HostDecoder(args.export)
    if model.cfg.vocab_size != 2048 or model.cfg.max_seq_len < n + 63:
        parser.error("not a C2K export with room for this trace")
    for token in ids[:-1]:
        model.step(token)
    token = ids[-1]
    for pos in range(n - 1, n + 63):
        logits, _ = model.step(token)
        next_id = int(logits.argmax())
        print(pos, token, next_id)
        token = next_id


if __name__ == "__main__":
    main()
