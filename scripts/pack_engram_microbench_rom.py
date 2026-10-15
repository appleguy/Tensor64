#!/usr/bin/env python3
"""Stage real packed L110 Engram tables into the engram_microbench ROM image.

Pads the base ROM to 2 MiB (0x200000) and appends real packed tables from
engram_tables_l110.bin so Cartridge SDRAM at 0x10200000 contains initialized,
denormal-free INT8 tables with verified scales.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
TABLES_PATH = Path("/Volumes/NVM/Tensor64-Private/working/t64q1/engram_tables_l110.bin")
ROM_PATH = ROOT / "benchmarks/n64/engram_microbench.z64"
STAGING_OFFSET = 0x200000  # 2 MiB offset (cartridge address 0x10200000)
TABLE_BYTES_TO_STAGE = 16 * 1024 * 1024  # 16 MiB of real tables


def main():
    if not ROM_PATH.is_file():
        raise SystemExit(f"ROM not found at {ROM_PATH}")
    if not TABLES_PATH.is_file():
        raise SystemExit(f"Tables not found at {TABLES_PATH}")

    rom_bytes = bytearray(ROM_PATH.read_bytes())
    if len(rom_bytes) > STAGING_OFFSET:
        raise ValueError(f"ROM exceeds 2 MiB staging offset ({len(rom_bytes)} > {STAGING_OFFSET})")

    # Pad ROM to 2 MiB
    rom_bytes += b"\0" * (STAGING_OFFSET - len(rom_bytes))

    # Read table payload (skip 256-byte header)
    tables_data = TABLES_PATH.read_bytes()[256:256 + TABLE_BYTES_TO_STAGE]
    rom_bytes += tables_data

    ROM_PATH.write_bytes(bytes(rom_bytes))
    print(f"Staged {len(tables_data)} bytes of real L110 tables at offset {STAGING_OFFSET:#x}.")
    print(f"Total ROM size: {len(rom_bytes)} bytes ({len(rom_bytes) / (1024*1024):.2f} MiB).")


if __name__ == "__main__":
    main()
