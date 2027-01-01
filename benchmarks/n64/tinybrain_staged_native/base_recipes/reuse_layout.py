"""Derive the V6 warm-reuse objects and sample words from linked inputs."""

import argparse
import json
from pathlib import Path
import struct
import subprocess

from rebuild import DEFAULT_TOOLS, STEM, payload_offset, tool


CART = 0x10000000
MARK = 0x13FDFC80
MARK_BYTES = 64
HEADER_BYTES = 1448
PROMPT_MAILBOX_BYTES = 160


def objects(elf, bin_dir, plan):
    symbols = {}
    for row in tool(bin_dir, "nm", "-nS", elf).decode().splitlines():
        fields = row.split()
        if len(fields) == 4:
            symbols[fields[-1]] = tuple(int(value, 16) for value in fields[:2])
    image = elf.read_bytes()

    def linked(name):
        address, size = symbols[name]
        start = payload_offset(image, address, size)
        return image[start:start + size]

    moves = tuple(struct.iter_unpack(">IIHHIHH", linked("vf_moves")))

    def remap(lba, sectors):
        for first, end, size, bands, to, group, band in moves:
            if first <= lba < end:
                index, remainder = divmod(lba - first, size)
                if remainder or size != sectors:
                    raise ValueError("attention band does not fit the card map")
                return to + index // bands * group + index % bands * band
        return lba

    attention = []
    for (lba, address, size), (pin,) in zip(
        struct.iter_unpack(">3I", linked("jvt_attn_keys")),
        struct.iter_unpack(">H", linked("jpk_by_index")),
        strict=True,
    ):
        if not pin:
            sectors, remainder = divmod(size, 512)
            if remainder:
                raise ValueError("attention band is not sector aligned")
            attention.append([remap(lba, sectors), sectors, address])
    table = plan["fixed"][:2]
    if len(attention) != 320 or plan["fixed"][2:] != attention:
        raise ValueError("linked fixed attention differs from the fill plan")
    if sum(sectors for _, sectors, _ in table) != 41377:
        raise ValueError("unexpected output table size")
    return {"table": table, "attention": attention}


def manifest(base, bin_dir, plan, layout):
    ranges = objects(base / f"{STEM}.elf", bin_dir, plan)
    used = [(row["address"], row["bytes"]) for key in ("fixed", "homes")
            for row in layout[key] if row["space"] == "cart"]
    used += [(address, sectors * 512) for parts in ranges.values()
             for _, sectors, address in parts]
    used += [tuple(page) for page in layout["pages"]]
    used.append((plan["head"], HEADER_BYTES + PROMPT_MAILBOX_BYTES))
    if any(address < MARK + MARK_BYTES and MARK < address + size for address, size in used):
        raise ValueError("reuse marks overlap another cartridge destination")

    rom = base / "full.z64"
    digest = subprocess.check_output(["zhash", str(rom)], text=True).split()[0]
    with rom.open("rb") as handle:
        def samples(parts, indexes):
            result = []
            for index in indexes:
                _, sectors, address = parts[index]
                for delta in (0, sectors * 256, sectors * 512 - 4):
                    handle.seek(address - CART + delta)
                    value, = struct.unpack(">I", handle.read(4))
                    result.append([address + delta, value])
            return result

        return {
            "mark_address": MARK, "mark_bytes": MARK_BYTES,
            "source_image_zhash": digest, "layout": plan["number"],
            "objects": {
                name: {"pieces": parts, "bytes": sum(n * 512 for _, n, _ in parts),
                       "samples": samples(parts, (0, 1) if name == "table" else (0, 159, 319))}
                for name, parts in ranges.items()
            },
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("fill_plan", type=Path)
    parser.add_argument("linked_map", type=Path)
    parser.add_argument("--bin-dir", type=Path, default=DEFAULT_TOOLS)
    args = parser.parse_args()
    plan = json.loads(args.fill_plan.read_text())
    layout = json.loads(args.linked_map.read_text())
    print(json.dumps(manifest(args.base, args.bin_dir, plan, layout), indent=2))


if __name__ == "__main__":
    main()

# — t64-build (gpt-6.2-sol, medium)
