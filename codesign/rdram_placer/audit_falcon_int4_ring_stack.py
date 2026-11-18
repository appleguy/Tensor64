"""Offline geometry check for the retained legacy INT4 HostMath SD decode ROM."""
import argparse
import json
from pathlib import Path
import struct

from audit_falcon_w8_stack_slab import intersection_bytes, pinned, words

ROM_SHA = "5d513f2b2498735de44791ace740944830e2b29e279e0a797cd5f50b7bcb0cf4"
BANK_SHA = "d3198d46bbbede6f75fba2d5c4ddf943902f8d9385e220d16a7086fbb0f20579"
STACK = (0x807F0000, 0x80800000)
RING_BYTES = 2 * 1696 * 8 * 36
BASE = STACK[1] - RING_BYTES


def walk(body, head_size, pins, cycles):
    """Ordered full-body/full-head addresses; no resets, errors or shortlist."""
    if not 0 <= pins <= 32 or any(not 0 < n <= RING_BYTES for n in [*body, head_size]):
        raise ValueError("invalid ring geometry")
    off = 0
    maximum = BASE
    first = None
    for cycle in range(1, cycles + 1):
        for descriptor, length in enumerate([*body, *([head_size] * (32 - pins))], 1):
            if off + length > RING_BYTES:
                off = 0
            lo, hi = BASE + off, BASE + off + length
            maximum = max(maximum, hi)
            overlap = intersection_bytes((lo, hi), STACK)
            if overlap and first is None:
                first = {"cycle": cycle, "descriptor": descriptor,
                         "destination": [hex(lo), hex(hi)], "overlap_bytes": overlap}
            off = (off + length) % RING_BYTES
    return {"pins": pins, "cycles": cycles, "max_destination_end": hex(maximum),
            "first_stack_intersection": first}


def inspect(rom_path, bank_path):
    rom = pinned(rom_path, ROM_SHA)
    # Boot SP = memsize + 0x7ffffff0.
    words(rom, 0x10AC, (0x3C02A400, 0x8C420000))
    words(rom, 0x1130, (0x3C037FFF, 0x3463FFF0, 0x00431021, 0x00800008, 0x0040E825))
    # Embedded loadable ELF, not a neighboring or similarly named verifier.
    if rom[0x1D00:0x1D06] != b"\x7fELF\x01\x02":
        raise ValueError("missing embedded ELF32 BE")
    words(rom, 0x196BC, (0x0C006310, 0, 0x3C037FF1, 0x24631800, 0x1000FEB4, 0x00431021))
    words(rom, 0x1A748, (0x03E00008, 0x8F828430))
    words(rom, 0x299D8, (0x8F828430, 0x3C037FFF, 0x3C108004, 0x00431021))
    # pin=min(6, slab_count), then ring base/size stores.
    words(rom, 0x194C0, (0x2C440007, 0x14800002, 0x00401825, 0x24030006,
                        0x10400014, 0xAE431B4C))
    words(rom, 0x1955C, (0xAC620004, 0x3C02000E, 0x00002825, 0x3442E800,
                        0x00002025, 0xAC620008))
    bank = pinned(bank_path, BANK_SHA)
    if bank[:8] != b"T64FHM01" or struct.unpack_from(">II", bank, 52) != (256, 217):
        raise ValueError("unexpected legacy INT4 directory")
    sizes = [struct.unpack_from(">I", bank, 256 + i * 32 + 20)[0] for i in range(217)]
    return {"evidence": "STATIC_RING_RESERVATION_AND_ORDERED_GEOMETRY_NOT_TARGET_TRACE",
            "rom_sha256": ROM_SHA, "bank_sha256": BANK_SHA, "initial_sp": "0x807ffff0",
            "stack_reserved": list(map(hex, STACK)), "ring_reserved": [hex(BASE), hex(STACK[1])],
            "ring_stack_reservation_overlap_bytes": intersection_bytes((BASE, STACK[1]), STACK),
            "ordered_exact_pins": walk(sizes[1:], sizes[0], 6, 128),
            "ordered_counterexample_not_exact_rom": walk(sizes[1:], sizes[0], 4, 2)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rom", required=True, type=Path)
    parser.add_argument("--bank", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(inspect(args.rom, args.bank), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
