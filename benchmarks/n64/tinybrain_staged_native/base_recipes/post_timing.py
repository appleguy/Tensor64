"""Add the qualified PI register timings to the fixed Peak3 queue."""

import argparse
from pathlib import Path
import struct

from rebuild import DEFAULT_INPUT, DEFAULT_TOOLS, STEM, apply_spans, assemble, tool, word


TEXT = 0x807F5C2C
LIMIT = 0x807F5FA0
PEAK_START = 0x807F5800
ROM_PAYLOAD = 0xC0500
RETURNS = {
    "look_checked": 0x800013C0,
    "normal_resume": 0x800011CC,
    "normal_end_resume": 0x800012C8,
    "filler_resume": 0x800015D0,
    "filler_end_resume": 0x80001680,
    "report_printf": 0x80010810,
    "report_resume": 0x8002F024,
}
HOOKS = {
    0x800013A4: ("relaxed_look", 0x8DA60050, 0x00CC5824),
    0x800011C4: ("relaxed_normal", 0x8E06007C, 0x95830010),
    0x800012C0: ("relaxed_normal_end", 0x8CA30914, 0x8CA20918),
    0x800015C8: ("relaxed_filler", 0xAD490000, 0x3C09A460),
    0x80001678: ("relaxed_filler_end", 0x8C820030, 0x8CA30914),
    0x80001520: ("relaxed_retry", 0x1000FFA0, 0x240E0001),
    0x8002F01C: ("relaxed_report", 0x3C058006, 0x02203825),
}


def extend_peak(image, body, packed):
    image = bytearray(image)
    flags = struct.unpack_from(">IHH", image, 36)
    if flags[2] != 32:
        raise ValueError("unexpected ELF program header layout")
    phoff = struct.unpack_from(">I", image, 28)[0]
    count = struct.unpack_from(">H", image, 44)[0]
    load = struct.Struct(">8I")
    for i in range(count):
        header = phoff + load.size * i
        kind, start, address, physical, size, memory, perms, align = load.unpack_from(image, header)
        if kind != 1 or address != PEAK_START:
            continue
        if (physical != address or size != TEXT - PEAK_START or memory != size
                or perms != 5 or align != 16 or (packed and start != ROM_PAYLOAD)):
            raise ValueError("unexpected Peak3 load range")
        if packed:
            offset = start + size
            if offset + len(body) > len(image) or any(image[offset:offset + len(body)]):
                raise ValueError("Peak3 ROM extension is not empty")
        else:
            # At the end of the unstripped ELF, keep all sections and symbols intact.
            offset = (len(image) + 15) & ~15
            image.extend(bytes(offset - len(image)) + image[start:start + size])
            start = offset
            offset += size
        image[offset:offset + len(body)] = body
        total = size + len(body)
        load.pack_into(image, header, 1, start, address, physical, total, total, perms, align)
        return image
    raise ValueError("missing existing Peak3 segment")


def build(base, out, originals, bin_dir):
    out.mkdir()
    names, [(_, _, body)] = assemble(bin_dir, out, "post_timing", {".text": (TEXT, LIMIT)},
                                     RETURNS, "relaxed_look")
    spans = []
    for at, (label, old, delay) in HOOKS.items():
        target = names[label]
        if not TEXT <= target < LIMIT or target & 3:
            raise ValueError(f"out-of-range hook {label}")
        jump = 0x08000000 | ((target >> 2) & 0x03FFFFFF)
        spans.append((at, word(old) + word(delay), word(jump) + word(0)))

    old_elf = base / f"{STEM}.elf"
    new_elf = out / old_elf.name
    new_elf.write_bytes(extend_peak(apply_spans(old_elf.read_bytes(), spans), body, False))
    if tool(bin_dir, "nm", "-nS", old_elf) != tool(bin_dir, "nm", "-nS", new_elf):
        raise ValueError("original linked symbols moved")

    marker = (originals / "build" / f"{STEM}.elf.stripped").read_bytes()[:44]
    for name in (f"{STEM}.z64", "full.z64"):
        source = (base / name).read_bytes()
        offset = source.find(marker)
        if offset < 0 or source.find(marker, offset + 1) != -1:
            raise ValueError("cannot identify the ROM ELF")
        image = extend_peak(apply_spans(source[offset:], spans), body, True)
        (out / name).write_bytes(source[:offset] + image)
    print(f"Peak3 PI timing: {len(body)} bytes added; original symbols fixed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--originals", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--bin-dir", type=Path, default=DEFAULT_TOOLS)
    args = parser.parse_args()
    build(args.base, args.out, args.originals, args.bin_dir)

# — t64-build (gpt-6.2-sol, medium)
