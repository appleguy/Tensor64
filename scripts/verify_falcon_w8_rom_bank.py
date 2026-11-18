#!/usr/bin/env python3
"""Read the Falcon TestFS bank via ROMPAK and DragonFS 2.0, without running the ROM."""
import argparse
import hashlib
import json
import mmap
from pathlib import Path
import struct
import sys

from codesign.event_sim.falcon_w8_source_tick import BANK_SHA

BANK_BYTES = 103346176  # The physical file includes sector padding.
NAME = b"model_weights.bin\0"


def require(condition, error):
    if not condition:
        raise ValueError(error)


def dragonfs_lookup(rom, name):
    """Resolve exact file path (NUL terminated) from the ROMPAK-mounted root."""
    require(name.endswith(b"\0") and b"\0" not in name[:-1], "invalid DragonFS search path")
    # Match libdragon's early 16-byte-aligned TOC search; do not scan for
    # payload magic or a copy of the bank at an address the runtime won't use.
    require(rom[:4] == b"\x80\x37\x12\x40", "expected big-endian Z64")
    toc = next((i for i in range(0x1000, 0x5000, 16) if rom[i:i+4] == b"TOC0"), None)
    require(toc is not None and toc + 16 <= len(rom), "missing ROMPAK TOC")
    toc_size, stride, count = struct.unpack_from(">3I", rom, toc + 4)
    toc_end = toc + toc_size
    require(5 <= stride < 1024 and 0 < count < 1024
            and 16 + count * stride <= toc_size and toc_end <= len(rom), "invalid TOC extent")
    files = []
    for i in range(count):
        start = toc + 16 + i * stride
        (offset,) = struct.unpack_from(">I", rom, start)
        member_name, nul, _ = rom[start+4:start+stride].partition(b"\0")
        require(member_name and nul and toc_end <= offset < len(rom), "invalid TOC entry")
        files.append((offset, member_name))
    require(len({offset for offset, _ in files}) == count, "aliased TOC entries")
    dfs = [offset for offset, name in files if name.endswith(b".dfs")]
    require(len(dfs) == 1, "expected exactly one ROMPAK .dfs")
    base = dfs[0]
    limit = min((offset for offset, _ in files if offset > base), default=len(rom))
    require(base + 256 <= limit, "truncated DragonFS root")
    lookup_size, flags = struct.unpack_from(">2I", rom, base)
    require(flags == 0xFFFFFFFF and rom[base+8:base+21] == b"DragonFS 2.0\0",
            "expected DragonFS 2.0 root")
    (lookup_rel,) = struct.unpack_from(">I", rom, base + 252)
    look = base + lookup_rel
    require(lookup_rel >= 256 and 8 <= lookup_size <= limit - look, "invalid DragonFS lookup extent")
    count, paths_rel = struct.unpack_from(">2I", rom, look)
    paths = base + paths_rel
    require(count > 0 and 8 + 16 * count == lookup_size and look + lookup_size <= paths < limit,
            "invalid DragonFS lookup header")
    target_hash = 0
    for c in name[:-1]:
        target_hash = (target_hash * 31 + c) & 0xFFFFFFFF
    matches = []
    previous = -1
    for i in range(count):
        path_hash, field, data_rel, data_len = struct.unpack_from(">4I", rom, look + 8 + 16*i)
        require(path_hash >= previous, "unsorted DragonFS hash index")
        previous = path_hash
        if path_hash != target_hash or field >> 20 != len(name):
            continue
        start = paths + (field & 0xFFFFF)
        require(start + len(name) <= limit, "truncated DragonFS path")
        if rom[start:start+len(name)] == name:
            matches.append((base + data_rel, data_len))
    return toc, base, look, matches


def verify(rom, expected_sha=BANK_SHA, expected_size=BANK_BYTES):
    toc, base, look, matches = dragonfs_lookup(rom, NAME)
    require(len(matches) == 1, "expected one DragonFS model_weights.bin lookup")
    start, length = matches[0]
    require(length == expected_size and base + 256 <= start and start + length <= look,
            "unexpected embedded W8 bank extent")
    with memoryview(rom) as view:
        bank_sha = hashlib.sha256(view[start:start+length]).hexdigest()
    require(bank_sha == expected_sha, "embedded bank differs from pinned Falcon W8 bank")
    return {"rom_sha256": hashlib.sha256(rom).hexdigest(), "bank_sha256": bank_sha,
            "bank_bytes": length, "rompak_toc_offset": toc, "dragonfs_offset": base,
            "bank_rom_offset": start,
            "scope": "static ROM-to-bank binding; not run provenance or parity"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rom", type=Path)
    parser.add_argument("--rom-sha256", required=True)
    args = parser.parse_args()
    try:
        with args.rom.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as rom:
            result = verify(rom)
        require(result["rom_sha256"] == args.rom_sha256, "ROM differs from independent pin")
    except (OSError, ValueError) as exc:
        print(f"No ROM bank receipt: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
