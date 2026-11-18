"""Bind the offline raw-SD prompt ROM and external bank, never a device."""
import argparse
import hashlib
import json
import mmap
from pathlib import Path
import sys

from codesign.rdram_placer.falcon_w8_hybrid_placement import ENCODER_BYTES, ENCODER_SHA
from scripts.verify_falcon_w8_rom_bank import BANK_BYTES, BANK_SHA, NAME, dragonfs_lookup, require

ENCODER = b"model_tokenizer.bin\0"
BASE_LBA = 10_000_000
LOGICAL_BYTES = 103_345_920


def verify(rom, *, encoder_sha=ENCODER_SHA, encoder_bytes=ENCODER_BYTES):
    toc, base, look, hits = dragonfs_lookup(rom, ENCODER)
    _, _, _, weight_hits = dragonfs_lookup(rom, NAME)
    require(not weight_hits, "raw-SD ROM unexpectedly exposes model_weights.bin")
    require(len(hits) == 1, "expected exactly one DragonFS model_tokenizer.bin")
    start, size = hits[0]
    end = start + size
    require(start % 2 == 0 and size % 2 == 0 and size == encoder_bytes
            and base + 256 <= start < end <= min(look, 0x03800000),
            "unsafe encoder extent (must lie below the USB aperture)")
    require(hashlib.sha256(rom[start:end]).hexdigest() == encoder_sha,
            "wrong linked encoder SHA-256")
    # The actual pinned padded weights exceed the entire lower cart window.
    require(len(rom) <= 0x03800000 < BANK_BYTES, "raw ROM exceeds conservative cart window")
    return {
        "rom_sha256": hashlib.sha256(rom).hexdigest(), "rom_bytes": len(rom),
        "rompak_toc_offset": toc, "dragonfs_offset": base,
        "encoder_rom_offset": start, "encoder_bytes": size, "encoder_sha256": encoder_sha,
        "encoder_pi_start": f"0x{0x10000000 + start:08x}",
        "encoder_pi_end": f"0x{0x10000000 + end:08x}",
        "model_weights_dfs_entry": False,
        "scope": "offline ROM/external file binding; not PI/SD, parity, or admission evidence",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rom", type=Path)
    p.add_argument("bank", type=Path)
    p.add_argument("--rom-sha256", required=True)
    a = p.parse_args()
    try:
        with a.rom.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as rom:
            result = verify(rom)
        require(result["rom_sha256"] == a.rom_sha256, "ROM differs from independent pin")
        with a.bank.open("rb") as f:
            require(a.bank.stat().st_size == BANK_BYTES and hashlib.file_digest(f, "sha256").hexdigest() == BANK_SHA,
                    "external bank differs from pinned padded file")
        result["external_bank"] = {"sha256": BANK_SHA, "bytes": BANK_BYTES,
                                   "logical_bytes": LOGICAL_BYTES,
                                   "expected_lba": [BASE_LBA, BASE_LBA + BANK_BYTES // 512]}
    except (OSError, ValueError) as exc:
        print(f"No raw prompt ROM receipt: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
