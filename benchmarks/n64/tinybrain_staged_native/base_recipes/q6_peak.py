"""Link the first-token Q6 peak overlay on the fixed Claim3speed guest."""

import argparse
from pathlib import Path
import struct
import subprocess

from check_mul_delay import audit, disassembly
from idle_head import vector_storage
from rebuild import DEFAULT_INPUT, DEFAULT_TOOLS, HERE, STEM, apply_spans, jal, tool, word


TEXT = 0x807F5800
READY = 0x807F5FA0
POOL = 0x807F5FC0
POOL_END = 0x807F7000
PACKED_TEXT = 0xC0500
TILE = 0x803D2680
STRIDE = 0x5820
UP = TILE + 0x2000
CHORDS = 0x80073670
SYMBOLS = {
    "q6_claim_init": 0x80001880,
    "q6_original_act": 0x80037FB4,
    "q6_act_return": 0x80037E5C,
    "q6_original_scale": 0x80042A00,
    "q6_phase": 0x802C52A0,
    "q6_wave_layer": 0x802996C4,
    "q6_first_up": UP,
    "q6_chords": CHORDS,
    "q6_peak_pool": POOL,
    "q6_peak_ready": READY,
}


def cache_sets(address, size):
    return {offset >> 4 & 511 for offset in range(address, address + size, 16)}


def colors():
    options = []
    slots = (POOL_END - POOL) // 64
    for tile in range(32):
        active = cache_sets(TILE + STRIDE * tile + 0x1800, 4096) | cache_sets(CHORDS, 1280)
        options.append([color for color in range(slots)
                        if not active & cache_sets(POOL + 64 * color, 64)])
    owners = {}

    def assign(tile, seen):
        for color in options[tile]:
            if color in seen:
                continue
            seen.add(color)
            if color not in owners or assign(owners[color], seen):
                owners[color] = tile
                return True
        return False

    for tile in sorted(range(32), key=lambda index: len(options[index])):
        if not assign(tile, set()):
            raise ValueError("no disjoint record placement for every activation slot")
    return [next(color for color, owner in owners.items() if owner == tile) for tile in range(32)]


def payload(out, bin_dir, scheduled):
    core, wrapper, linked = (out / name for name in ("peak.o", "wrapper.o", "peak.elf"))
    defines = ["-DQ6_PEAK3"] if scheduled else []
    subprocess.run([bin_dir / "mips64-elf-gcc", "-march=vr4300", "-mtune=vr4300", "-mabi=o64",
                    "-O2", "-ffp-contract=off", "-fno-fast-math", "-G0", "-mno-abicalls", "-fno-pic",
                    "-ffreestanding", *defines, "-c", HERE / "q6_peak.c", "-o", core], check=True)
    source = (HERE / "q6_peak.S").read_text()
    source += "\n.section .rodata\n.globl q6_slot_color\nq6_slot_color:\n.byte "
    source += ",".join(map(str, colors())) + "\n"
    tool(bin_dir, "gcc", "-march=vr4300", "-mabi=o64", "-mno-abicalls", "-fno-pic",
         "-x", "assembler", "-c", "-o", wrapper, "-", input=source.encode())
    script = out / "peak.ld"
    script.write_text(f"SECTIONS {{ .payload {TEXT:#x} : {{ *(.text*) *(.rodata*) }} }}\n")
    definitions = [f"--defsym={name}={address:#x}" for name, address in SYMBOLS.items()]
    objects = [wrapper, core]
    if scheduled:
        schedule = out / "peak3.o"
        tool(bin_dir, "gcc", "-march=vr4300", "-mabi=o64", "-mno-abicalls", "-fno-pic",
             "-c", HERE / "q6_peak3.S", "-o", schedule)
        objects.append(schedule)
    tool(bin_dir, "ld", "-T", script, "-e", "q6_peak_init", *definitions, "-o", linked, *objects)
    names = {fields[2]: int(fields[0], 16) for line in tool(bin_dir, "nm", linked).decode().splitlines()
             if len(fields := line.split()) == 3}
    raw = out / "peak.bin"
    tool(bin_dir, "objcopy", "-j", ".payload", "-O", "binary", linked, raw)
    data = raw.read_bytes()
    if TEXT + len(data) > READY:
        raise ValueError(f"peak payload exceeds its RDRAM reservation: {len(data)} bytes")
    return linked, names, data


def add_load(elf, data, packed):
    image = vector_storage(elf, packed=True) if packed else bytearray(elf)
    index = 2 if packed else 3
    header = 52 + 32 * index
    if any(image[header:header + 32]):
        raise ValueError("no empty ELF program header slot")
    start = PACKED_TEXT if packed else (len(image) + 15) & ~15
    if packed and (len(image) < start + len(data) or any(image[start:start + len(data)])):
        raise ValueError("peak overlay needs empty ROM padding")
    if not packed:
        image.extend(bytes(start - len(image)))
    image[start:start + len(data)] = data
    struct.pack_into(">H", image, 44, index + 1)
    struct.pack_into(">8I", image, header, 1, start, TEXT, TEXT, len(data), len(data), 5, 16)
    return image


def build(out, base, originals, bin_dir, scheduled):
    out.mkdir()
    payload_elf, names, data = payload(out, bin_dir, scheduled)
    words = {
        0x8002E6E8: (jal(SYMBOLS["q6_claim_init"]), jal(names["q6_peak_init"])),
        0x8002E6F4: (0x34037000, 0x34030000 | (TEXT & 0xFFFF)),
        0x800734D4: (SYMBOLS["q6_original_act"], names["q6_act_hook"]),
        0x80042C0C: (jal(SYMBOLS["q6_original_scale"]), jal(names["q6_scale_hook"])),
    }
    spans = [(address, word(old), word(new)) for address, (old, new) in words.items()]
    elf = base / f"{STEM}.elf"
    linked = out / elf.name
    linked.write_bytes(add_load(apply_spans(elf.read_bytes(), spans), data, False))
    if tool(bin_dir, "nm", "-nS", elf) != tool(bin_dir, "nm", "-nS", linked):
        raise ValueError("an original symbol moved")
    if scheduled:
        listing = disassembly(bin_dir, [linked, payload_elf])
        ranges = [(TEXT, names["q6_slot_color"]), (0x8002E6E8, 0x8002E6F8),
                  (0x80037D08, 0x80037D14), (0x80042C0C, 0x80042C18)]
        dispatch = [(0x80037D0C, 0x800734D4)]
        audit(linked.read_bytes(), listing, ranges, dispatch)
    marker = (originals / "build" / f"{STEM}.elf.stripped").read_bytes()[:52]
    for rom in (f"{STEM}.z64", "full.z64"):
        source = (base / rom).read_bytes()
        offset = source.find(marker)
        if offset < 0 or source.find(marker, offset + 1) != -1:
            raise ValueError("cannot locate the packed ELF")
        patched = add_load(apply_spans(source[offset:], spans), data, True)
        if scheduled:
            audit(patched, listing, ranges, dispatch)
        (out / rom).write_bytes(source[:offset] + patched)
    print(f"Q6 peak: {len(data)} payload bytes; {len(words)} checked words; linked symbols fixed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--originals", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--bin-dir", type=Path, default=DEFAULT_TOOLS)
    parser.add_argument("--peak3", action="store_true")
    args = parser.parse_args()
    build(args.out, args.base, args.originals, args.bin_dir, args.peak3)

# — t64-build (gpt-6.2-sol, medium)
