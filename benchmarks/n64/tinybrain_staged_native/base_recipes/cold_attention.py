"""Apply optional tight attention and CPU loop order changes to packed Peak3."""

import argparse
from pathlib import Path
import struct

from loop_orders import loop_spans
from post_timing import TEXT, LIMIT, extend_peak
from rebuild import (DEFAULT_INPUT, DEFAULT_TOOLS, HERE, STEM, apply_spans,
                     assemble, jal, payload_offset, tool, word)


ORIGINAL_SD = 0x8001DF40
ATTENTION_CALLS = (0x800278E0, 0x80027960)
ATTENTION_KEYS = 0x80070EB8
ATTENTION_KEYS_BYTES = 0x1200


def attention_spans(image, out, bin_dir):
    names, [(_, _, body)] = assemble(
        bin_dir, out, "cold_attention", {".text": (TEXT, LIMIT)},
        {"original_sd": ORIGINAL_SD}, "tight_attention_sd")
    at = payload_offset(image, ATTENTION_KEYS, ATTENTION_KEYS_BYTES)
    keys = image[at:at + ATTENTION_KEYS_BYTES]
    sizes = [size for _, _, size in struct.iter_unpack(">III", keys)]
    if sizes.count(28672) != 336 or sizes.count(52224) != 48:
        raise ValueError("unexpected tight Peak3 attention packet table")
    spans = [(pc, word(jal(ORIGINAL_SD)), word(jal(names["tight_attention_sd"])))
             for pc in ATTENTION_CALLS]
    return spans, body


def build(base, out, originals, bin_dir, reference, tight_attention, orders):
    out.mkdir()
    old = base / f"{STEM}.elf"
    image = old.read_bytes()
    spans, body = attention_spans(image, out, bin_dir) if tight_attention else ([], b"")
    if orders:
        spans.extend(loop_spans(bin_dir, out, orders, reference.read_bytes()))

    def patch(data, packed):
        patched = apply_spans(data, spans)
        return extend_peak(patched, body, packed) if body else patched

    new = out / old.name
    new.write_bytes(patch(image, False))
    if tool(bin_dir, "nm", "-nS", old) != tool(bin_dir, "nm", "-nS", new):
        raise ValueError("original linked symbols moved")
    marker = (originals / "build" / f"{STEM}.elf.stripped").read_bytes()[:44]
    for name in (f"{STEM}.z64", "full.z64"):
        source = (base / name).read_bytes()
        location = source.find(marker)
        if location < 0 or source.find(marker, location + 1) != -1:
            raise ValueError("cannot locate the ROM ELF")
        (out / name).write_bytes(source[:location] + patch(source[location:], True))
    print(f"Cold card: {len(spans)} in-place edits; original symbols fixed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--originals", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--bin-dir", type=Path, default=DEFAULT_TOOLS)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--tight-attention", action="store_true")
    parser.add_argument("--loop-orders", type=Path)
    args = parser.parse_args()
    if args.loop_orders and not args.reference:
        parser.error("--loop-orders needs the unchanged Peak3 --reference ELF")
    if not args.tight_attention and not args.loop_orders:
        parser.error("select at least one option")
    build(args.base, args.out, args.originals, args.bin_dir,
          args.reference, args.tight_attention, args.loop_orders)

# — t64-build (gpt-6.2-sol, medium)
