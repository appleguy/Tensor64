#!/usr/bin/env python3
"""Deterministic 2 KiB cartridge PI payload; no external model data needed."""
import sys
from pathlib import Path

if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: gen_pi_fixture.py OUTPUT")
    Path(sys.argv[1]).write_bytes(bytes(range(256)) * 8)
