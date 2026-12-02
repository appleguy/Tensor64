#!/usr/bin/env python3
"""Slice one width's entry out of the validated v2 kernel for an RSPQ overlay.

The committed kernel (benchmarks/n64/rsp/pebble_tile_gemv_v2.S) ends each
entry with `break` because it was validated as a standalone RSP program.  An
RSPQ command must return with `jr ra`, so this build-time transform takes the
entry's lines verbatim and replaces that one terminal `break`.  The kernel
file itself is never modified.
"""
from __future__ import annotations

import argparse
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernel", type=Path, required=True)
    ap.add_argument("--entry", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    lines = args.kernel.read_text().splitlines(keepends=True)
    starts = [i for i, ln in enumerate(lines) if ln.rstrip() == args.entry + ":"]
    assert len(starts) == 1, (args.entry, starts)
    start = starts[0]

    end = None
    for j in range(start + 1, len(lines)):
        s = lines[j].strip()
        if s == "break":
            end = j
            break
        if s.startswith(".Lentry"):
            break
    assert end is not None, f"no terminal break for {args.entry}"

    body = lines[start:end] + ["    jr ra\n", "    nop\n"]
    args.out.write_text("".join(body))
    print(f"{args.entry}: {end - start} kernel lines + jr ra -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
