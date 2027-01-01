"""Put a cold-only output suffix reader on the fixed Claim3speed V6 guest."""

import argparse
import json
import math
from pathlib import Path
import struct

from rebuild import HERE, DEFAULT_TOOLS, STEM, apply_spans, jal, tool, word


VECTOR = 0x80000188
PACKED_VECTOR_OFFSET = 0xC0074
CODE_LIMIT = 0x278
LOAD_BYTES = 0x400
GP = 0x800A5C90
FRONT_LIMIT = 0x8009E0E4
BACK_LIMIT = FRONT_LIMIT + 2
IDLE_READS = 0x8009E0DE
CALLS = {
    "claim_init": 0x80001880, "launch_project": 0x80003C00,
    "queue_sd": 0x8001DF40, "queue_kick": 0x8001F020,
    "fetch_continue": 0x8002C2CC, "burst_post": 0x8002105C,
}


def profile(plan_file):
    rows, preview = json.loads(plan_file.read_text())["pieces"][:2]
    lba, split, cart = rows
    next_lba, preview_sectors, preview_cart = preview
    end = split + preview_sectors
    if next_lba != lba + split or cart % 512 or preview_cart % 512 or end > 65535:
        raise ValueError("invalid linked output extents")
    # Bound from the resident-O replay: two starts and long jumps,
    # one controller service, and the fully loaded per-sector price.
    bound_mb_s = 8 * 62.5
    controller_us = (96 + 35 + 78) / 93.75 + 2 + 5 * 2
    return {
        "head_lba": lba, "head_split": split, "head_end": end,
        "head_width": 128, "rows_base": cart,
        "preview_adjust": preview_cart - split * 512,
        "reserve_bytes": math.ceil(bound_mb_s * (2 * (257 + 120) + controller_us)),
        "sector_bound_bytes": math.ceil(bound_mb_s * 512 / 45.24),
    }


def build_helper(out, bin_dir, values):
    source = "".join(f".equ {name}, {value:#x}\n" for name, value in values.items())
    source += (HERE / "idle_head.S").read_text()
    obj = out / "head.o"
    elf = out / "head.elf"
    tool(bin_dir, "as", "-EB", "-mabi=32", "--fatal-warnings", "-o", obj, "-", input=source.encode())
    definitions = [f"--defsym={name}={address:#x}" for name, address in CALLS.items()]
    tool(bin_dir, "ld", "-Ttext", f"{VECTOR + 8:#x}", "-e", "head_init", *definitions, "-o", elf, obj)
    # .text starts at the first 16-byte boundary after the existing vectors.
    names = {
        row[2]: int(row[0], 16)
        for line in tool(bin_dir, "nm", elf).decode().splitlines()
        if len(row := line.split()) == 3
    }
    binary = out / "head.bin"
    tool(bin_dir, "objcopy", "-j", ".text", "-O", "binary", elf, binary)
    code = binary.read_bytes()
    start = names["head_init"]
    if not VECTOR <= start or start + len(code) > VECTOR + CODE_LIMIT:
        raise ValueError(f"output reader needs {len(code)} bytes at {start:#x}")
    return names, (start, bytes(len(code)), code)


def vector_storage(elf, packed):
    """Extend the existing vector LOAD into unused padding without moving live addresses."""
    at = 52 if packed else 84
    offset = 0x74 if packed else 0x1000
    following = 0x200 if packed else 0x1400
    first = (1, offset, 0x80000000, 0x80000000, 0x188, 0x188, 5, 0x1000)
    if (struct.unpack_from(">I", elf, 28)[0] != 52
            or struct.unpack_from(">HH", elf, 42) != (32, 2 if packed else 3)
            or struct.unpack_from(">8I", elf, at) != first
            or struct.unpack_from(">4I", elf, at + 32) != (1, following, 0x80000400, 0x80000400)):
        raise ValueError("unexpected vector LOAD layout")
    target = PACKED_VECTOR_OFFSET if packed else offset
    result = bytearray(elf)
    if packed:
        if target + LOAD_BYTES > len(elf) or any(elf[target:target + LOAD_BYTES]):
            raise ValueError("vector extension needs zero ROM padding")
        result[target:target + 0x188] = elf[offset:offset + 0x188]
        result[offset:offset + 0x188] = bytes(0x188)
    elif any(elf[offset + 0x188:offset + LOAD_BYTES]):
        raise ValueError("vector extension needs zero ELF padding")
    struct.pack_into(">8I", result, at, 1, target, *first[2:4], LOAD_BYTES, LOAD_BYTES, *first[6:])
    return result


def edits(names, values):
    split, end = values["head_split"], values["head_end"]
    changes = {
        0x8002E8EC: (0x8F87843C, 0x97870000 | ((IDLE_READS - GP) & 0xFFFF)),
        0x8002E6E8: (jal(CALLS["claim_init"]), jal(names["head_init"])),
        0x8003A418: (jal(CALLS["launch_project"]), jal(names["head_launch"])),
        0x8002C2C4: (0xAF968440, jal(names["head_early"]) ^ 0x04000000),
        # The old second-extent burst builds a full-width descriptor in place.
        0x800212DC: (0x1000FF5F, jal(names["burst_shape"]) ^ 0x04000000),
        0x800212F8: (0x1000FF58, jal(names["burst_shape"]) ^ 0x04000000),
    }
    for address, reg, limit in (
        (0x800014CC, 2, FRONT_LIMIT), (0x800014E0, 2, BACK_LIMIT),
        (0x80020FB8, 2, BACK_LIMIT), (0x80021010, 23, FRONT_LIMIT),
        (0x8002101C, 4, BACK_LIMIT),
        (0x8002C2D4, 5, FRONT_LIMIT), (0x8002C32C, 5, FRONT_LIMIT),
        (0x8002C33C, 5, BACK_LIMIT),
        (0x8002D844, 2, FRONT_LIMIT), (0x8002D854, 2, BACK_LIMIT),
        (0x8002E0E0, 2, BACK_LIMIT),
    ):
        original = 0x34000000 | reg << 16 | (end if limit == BACK_LIMIT else split)
        replacement = 0x97800000 | reg << 16 | ((limit - GP) & 0xFFFF)
        changes[address] = original, replacement
    return [(at, word(old), word(new)) for at, (old, new) in changes.items()] + [
        (0x8005D28C, b"gaps", b"idle"),
    ]


def build(out, bin_dir, base, plan, originals, demand_check):
    values = profile(plan) | {"demand_check": int(demand_check)}
    out.mkdir()
    names, code = build_helper(out, bin_dir, values)
    spans = [code, *edits(names, values)]
    ref_elf = base / f"{STEM}.elf"
    ref_symbols = tool(bin_dir, "nm", "-nS", ref_elf)
    for line in ref_symbols.decode().splitlines():
        fields = line.split()
        if len(fields) == 4:
            address, size = map(lambda value: int(value, 16), fields[:2])
            if any(address < end and address + size > start for start, end in
                   ((FRONT_LIMIT, BACK_LIMIT + 2), (IDLE_READS, IDLE_READS + 2))):
                raise ValueError(f"read-ahead state overlaps {fields[3]}")
    image = out / ref_elf.name
    image.write_bytes(apply_spans(vector_storage(ref_elf.read_bytes(), packed=False), spans))
    if ref_symbols != tool(bin_dir, "nm", "-nS", image):
        raise ValueError("a linked symbol moved")
    marker = (originals / "build" / f"{STEM}.elf.stripped").read_bytes()[:52]
    for name in (f"{STEM}.z64", "full.z64"):
        rom = (base / name).read_bytes()
        where = rom.find(marker)
        if where < 0 or rom.find(marker, where + 1) != -1:
            raise ValueError("cannot uniquely locate the boot ELF")
        patched = apply_spans(vector_storage(rom[where:], packed=True), spans)
        (out / name).write_bytes(rom[:where] + patched)
    print(f"Idle head: {len(code[2])} vector bytes, {len(spans) - 1} words; linked symbols fixed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="rebuilt Claim3speed directory")
    parser.add_argument("plan", type=Path, help="ComboA Joint2 fill recipe")
    parser.add_argument("out", type=Path, help="new output directory")
    parser.add_argument("--bin-dir", type=Path, default=DEFAULT_TOOLS)
    parser.add_argument("--originals", type=Path,
                        default=Path("/Volumes/NVM/T64-build/t64-kernels-scout-ax-comboa-joint2"))
    parser.add_argument("--check-demand", action="store_true",
                        help="Ares only: demand the next prefix sector during the first idle read")
    a = parser.parse_args()
    build(a.out, a.bin_dir, a.base, a.plan, a.originals, a.check_demand)

# — t64-build (gpt-6.2-sol, medium)
