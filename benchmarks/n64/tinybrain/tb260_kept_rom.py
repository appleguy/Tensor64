#!/usr/bin/env python3
"""Attach the fixed TB260Q8R kept sectors to a MODEL_KEEP_260 program."""

import argparse
import json
import re
import shlex
import struct
import subprocess
from pathlib import Path


SECTOR = 512
BASE = 0x10000000
FIRST = 0x10100000
END = 0x11A79800
MAGIC = 0x4B323630
FOOTER = struct.pack(">III", MAGIC, MAGIC ^ 0xFFFFFFFF, 0x4B363047)
FILE_BYTES = 298196480


def kept_spans():
    table = Path(__file__).with_name("tb260-kept.h").read_text()
    spans = [
        (int(sector), int(count), int(cart, 16))
        for sector, count, cart in re.findall(r"\{(\d+)u, (\d+)u, (0x[0-9a-f]+)u\}", table)
    ]
    cart_end = FIRST
    disk_end = 0
    for sector, count, cart in sorted(spans):
        if count <= 0 or sector < disk_end or (sector + count) * SECTOR > FILE_BYTES:
            raise ValueError("Invalid or overlapping kept file spans")
        disk_end = sector + count
    for _, count, cart in spans:
        if cart != cart_end:
            raise ValueError("Kept cart spans must be consecutive")
        cart_end += count * SECTOR
    if cart_end != END:
        raise ValueError("Kept cart spans do not match the guest range")
    return spans


def mark_program(program):
    if not (0x1000 <= len(program) <= FIRST - BASE and program[:4] == bytes.fromhex("80371240")):
        raise ValueError("Expected a big-endian ROM that fits below the kept map")
    if any(program[0x34:0x38]):
        raise ValueError("Expected an unmarked cold ROM")
    return program[:0x34] + struct.pack(">I", MAGIC) + program[0x38:]


def write_rom(program, output, spans, source):
    with output.open("xb") as rom:
        rom.write(program)
        for sector, count, cart in spans:
            data = source(sector, count)
            if len(data) != count * SECTOR:
                raise ValueError(f"Short read from packed model at sector {sector}")
            rom.seek(cart - BASE)
            rom.write(data)
        rom.write(FOOTER)
        # Match the standard ROM page alignment.
        rom.truncate((rom.tell() + 0x3FFF) & ~0x3FFF)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cold", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--packed", type=Path, help="use a local TB260Q8R file instead of the flux source")
    parser.add_argument("--capture-fill", type=Path, help="write an operator SD fill plan and a small marked ROM")
    parser.add_argument("--file-lba", type=int, help="verified card LBA of packed model sector zero")
    args = parser.parse_args()
    spans = kept_spans()
    program = mark_program(args.cold.read_bytes())
    if args.capture_fill is not None:
        if args.packed is not None or args.file_lba is None or not 0 <= args.file_lba <= 2**32 - FILE_BYTES // SECTOR:
            parser.error("capture fill needs a valid --file-lba and uses the card directly")
        plan = {
            "pieces": [(args.file_lba + sector, count, cart) for sector, count, cart in spans],
            "header": (END, FOOTER.hex()),
        }
        with args.capture_fill.open("x") as out:
            json.dump(plan, out)
            out.write("\n")
        with args.output.open("xb") as out:
            out.write(program)
        return
    if args.file_lba is not None:
        parser.error("--file-lba requires --capture-fill")
    if args.packed:
        if args.packed.stat().st_size != FILE_BYTES:
            raise ValueError("Unexpected packed model size")
        with args.packed.open("rb") as packed:
            def read(sector, count):
                packed.seek(sector * SECTOR)
                return packed.read(count * SECTOR)

            write_rom(program, args.output, spans, read)
        return

    reads = [(sector * SECTOR, count * SECTOR) for sector, count, _ in spans]
    remote = f"""import os
import sys
with open("TB260Q8R.gguf", "rb") as packed:
    if os.fstat(packed.fileno()).st_size != {FILE_BYTES}:
        raise ValueError("Unexpected packed model size")
    for offset, size in {reads!r}:
        packed.seek(offset)
        sys.stdout.buffer.write(packed.read(size))
"""
    with subprocess.Popen(
        ["fleet-ssh", "-C", "/mnt/d/t64/tiny-260m", "flux", "python3 -c " + shlex.quote(remote)],
        stdout=subprocess.PIPE,
    ) as process:
        write_rom(program, args.output, spans, lambda _sector, count: process.stdout.read(count * SECTOR))
        if process.wait():
            raise RuntimeError("Packed source stream failed")


if __name__ == "__main__":
    main()
