"""Check stack/slab intersection in the exact retained Falcon W8 ROM/ELF pairs.

This reads files only; it never touches hardware or runs a guest. The
instruction witnesses are pinned to these exact revisions, not a general
MIPS decoder.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct

RDRAM_BYTES = 8 << 20
RDRAM_END = 0x80000000 + RDRAM_BYTES
BANK_SHA = "ecfc7e7a194890e285d998e91f613cf255030f928fbdf213db115cba9c8cb0a1"
PINNED = {
    "testfs": ("701983cd4dfb936c29b5d42b5f9d9672f55e809cf283f112d82847f5dc40c60b",
               "e719f56e7fbc6cae9d4f958c397cf1041477770ca002afb63ced6868045b52e4",
               0x8001AB10, 0x80038F5C, 0x8001E96C),
    "sd": ("9b04f1fddce144f5f2469dbc5ac4bb217612d3389bf0b98711104abafb6b0a3d",
           "9d1a27ad2f5544b4a6a757da0f7c3be59300ead1db92fc54887d098ad41a87b2",
           0x8001AC10, 0x80037CBC, 0x8001EA6C),
}


def pinned(path, sha):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError(f"wrong pinned SHA-256: {path.name}")
    return data


def words(data, offset, expected):
    found = struct.unpack_from(f">{len(expected)}I", data, offset)
    if found != expected:
        raise ValueError(f"instruction witness mismatch at file offset {offset:#x}")


def elf_words(data, address, expected):
    if data[:6] != b"\x7fELF\x01\x02":
        raise ValueError("expected big-endian ELF32")
    (phoff,) = struct.unpack_from(">I", data, 28)
    phentsize, phnum = struct.unpack_from(">HH", data, 42)
    if phentsize != 32:
        raise ValueError("unknown program header extent")
    for i in range(phnum):
        kind, off, va, _, size, _, flags, _ = struct.unpack_from(">8I", data, phoff + i * phentsize)
        if kind == 1 and flags & 1 and va <= address and address + 4 * len(expected) <= va + size:
            words(data, off + address - va, expected)
            return
    raise ValueError("no matching executable load span")


def intersection_bytes(a, b):
    if a[0] > a[1] or b[0] > b[1]:
        raise ValueError("invalid half-open interval")
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))


def inspect(rom_root, bank_path, flavor):
    rom_sha, elf_sha, slab_i, heap_i, mem_i = PINNED[flavor]
    rom = pinned(rom_root / f"falcon_w8_{flavor}.z64", rom_sha)
    elf = pinned(rom_root / f"build_falcon_w8_{flavor}" / f"falcon_w8_{flavor}.elf", elf_sha)

    # Stage 3: v0 <- boot memsize; v0 += 0x7ffffff0; jump to app, SP <- v0.
    words(rom, 0x10AC, (0x3C02A400, 0x8C420000))
    words(rom, 0x1130, (0x3C037FFF, 0x3463FFF0, 0x00431021, 0x00800008, 0x0040E825))
    # App start through main call contains no SP write or stack pivot.
    elf_words(elf, 0x80000414, (0x3C02A400, 0x8C480000, 0xAF888430))
    elf_words(elf, mem_i, (0x8F828430,))
    # benchmark_falcon_decoder slab base = get_memory_size() + 0x7ff11800.
    elf_words(elf, slab_i, (0x3C037FF1, 0x24631800, 0x00431021))
    # sbrk heap limit = boot memsize + 0x7fff0000.
    elf_words(elf, heap_i, (0x3C037FFF, 0x3C108005, 0x00431021))

    bank = pinned(bank_path, BANK_SHA)
    hdr = struct.unpack_from(">8s26I", bank)
    if hdr[0] != b"T64FHW01" or hdr[12:14] != (256, 217):
        raise ValueError("unexpected pinned bank directory")
    entry = struct.Struct(">8I")
    sizes = [entry.unpack_from(bank, 256 + i * 32)[5] for i in range(217)]
    slab_start = RDRAM_BYTES + 0x7FF11800
    if slab_start + sizes[1] != RDRAM_END or max(sizes) != sizes[1]:
        raise ValueError("unexpected first-body slab extent")

    stack = (RDRAM_BYTES + 0x7FFF0000, RDRAM_END)
    first_embed = (slab_start, slab_start + sizes[0])
    first_body = (slab_start, slab_start + sizes[1])
    shifted = (stack[0] - sizes[1], stack[0])
    initial_sp = RDRAM_BYTES + 0x7FFFFFF0
    if not first_body[0] <= initial_sp < first_body[1]:
        raise ValueError("expected initial SP to be inside first body destination")
    return {
        "evidence": "STATIC_STACK_SLAB_CONFLICT_NOT_HISTORICAL_EXIT_CAUSE",
        "flavor": flavor, "rom_sha256": rom_sha, "sibling_elf_sha256": elf_sha, "bank_sha256": BANK_SHA,
        "initial_sp": hex(initial_sp), "stack_reserved": list(map(hex, stack)),
        "first_embedding_destination": list(map(hex, first_embed)),
        "first_embedding_stack_overlap_bytes": intersection_bytes(stack, first_embed),
        "first_body_destination": list(map(hex, first_body)),
        "first_body_stack_overlap_bytes": intersection_bytes(stack, first_body),
        "alternative_below_stack_not_linked_or_tested": list(map(hex, shifted)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rom-root", type=Path, required=True)
    parser.add_argument("--bank", type=Path, required=True)
    args = parser.parse_args()
    result = [inspect(args.rom_root, args.bank, f) for f in PINNED]
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
