#!/usr/bin/env python3
"""Keep C2K weights out of the cart memory that libdragon's USB logging overwrites.

The reserved windows and the overlap check are the A2 fix's (x5v6_moe, commit c5c674684). C2K starts from finished core
files, so the gap goes in by moving layer 1 inside the staged last core file. The runtime reads each layer's offset from
the core header, so it needs no change.
"""
from __future__ import annotations

import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts import x5v6_moe as moe  # noqa: E402

LAST_CORE, COUNT, WIDTH = "x5v6_core_4.bin", 10, 640
USB_END = moe.USB_DEBUG_ROM_OFF + moe.USB_DEBUG_RESERVE


def pad_last_core(fsroot: Path) -> int:
    """Call once, with every other ROM file staged. Returns the gap added before layer 1."""
    path = fsroot / LAST_CORE
    data = path.read_bytes()
    l0, l1 = moe.validate_group(data, COUNT, WIDTH)
    start = l1["shared_off"]
    if start != l0["expert_off"] + COUNT * l0["expert_bytes"]:
        raise ValueError(f"{path} already has a gap")
    # The ROM filesystem puts core_4 after every other file, so it starts at least this far in.
    before = sum(p.stat().st_size for p in fsroot.iterdir() if p.is_file() and p != path)
    gap = max(0, -(-(USB_END - before - start) // 64) * 64)
    out = bytearray(data[:start] + bytes(gap) + data[start:])
    struct.pack_into(">I", out, 32, start + gap)
    struct.pack_into(">I", out, 40, l1["expert_off"] + gap)
    moe.validate_group(bytes(out), COUNT, WIDTH)
    path.write_bytes(out)
    return gap


def check_rom(image: bytes, fsroot: Path) -> dict:
    """Find every staged file in the finished ROM; refuse it if a byte the console reads is in a reserved window."""
    where, reads = {}, {}
    for p in sorted(fsroot.iterdir()):
        data = p.read_bytes()
        at = image.find(data)
        if at < 0 or image.find(data, at + 1) >= 0:
            raise ValueError(f"cannot place {p.name} in the ROM")
        where[p.name] = dict(rom_offset=at, bytes=len(data))
        if p.name.startswith("x5v6_core_"):
            reads[p.name] = moe.read_ranges(data, COUNT, WIDTH)
    bad = moe.cart_window_violations(where, reads)
    if bad:
        raise ValueError("ROM bytes in a reserved window:\n" + "\n".join(bad))
    at = where[LAST_CORE]["rom_offset"]
    return dict(rom_bytes=len(image), usb_window=[moe.USB_DEBUG_ROM_OFF, USB_END], save_area=moe.SAVE_ROM_OFF,
                last_core_reads=[[at + lo, at + hi] for lo, hi in reads[LAST_CORE]])


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "pad":
        print("gap", pad_last_core(Path(sys.argv[2])))
    elif len(sys.argv) == 4 and sys.argv[1] == "check":
        print(check_rom(Path(sys.argv[2]).read_bytes(), Path(sys.argv[3])))
    else:
        raise SystemExit("usage: cdb3_rom_layout.py pad FSROOT | check ROM FSROOT")
