"""Build the fixed-address V6 warm-reuse overlay on Peak3."""

import argparse
import json
from pathlib import Path
import subprocess

from head6 import LIMIT, TEXT, add_load
from rebuild import DEFAULT_INPUT, DEFAULT_TOOLS, HERE, STEM, apply_spans, jal, tool, word


SYMBOLS = {
    "reuse_open_mode": 0x800016C0, "reuse_peek": 0x800020A0,
    "reuse_poke": 0x8001F960, "reuse_command": 0x8001FAA0,
    "reuse_retain": 0x8001D100, "reuse_close_reply": 0x8002AB80,
    "reuse_table_cold": 0x8002A6D8, "reuse_table_ready": 0x8002A6D0,
    "reuse_attention_cold": 0x80027958, "reuse_attention_ready": 0x800277CC,
    "reuse_rows": 0x8009E0D4, "reuse_rom_there": 0x8009E168,
    "reuse_impure": 0x8009DF40, "fprintf": 0x80010810,
}


def source(layout):
    version = bytes.fromhex(layout["source_image_zhash"])
    if len(version) != 32 or layout["mark_bytes"] != 64:
        raise ValueError("expected the V6 reuse layout manifest")
    version = [int.from_bytes(version[i:i + 4], "big") for i in range(0, 16, 4)]
    declarations, objects = ['#include "reuse_marks.h"', 'extern char reuse_mark_start[];'], []
    for index, name in enumerate(("table", "attention")):
        obj = layout["objects"][name]
        samples = ", ".join(f"{{{address:#x}u, {value:#x}u}}" for address, value in obj["samples"])
        declarations.append(f"static const struct reuse_sample {name}[] = {{{samples}}};")
        identity = [obj["pieces"][0][2], obj["bytes"], layout["layout"], *version]
        words = ", ".join(f"{value:#x}u" for value in identity)
        mark = f"(uintptr_t)(reuse_mark_start + {32 * index})"
        objects.append(f"    {{{mark}, {{{words}}}, {name}, sizeof {name} / sizeof *{name}}}")
    declarations.append("const struct reuse_object reuse_objects[2] = {\n" + ",\n".join(objects) + "\n};")
    return "\n".join(declarations) + "\n"


def payload(out, bin_dir, layout, *, text=TEXT, limit=LIMIT, head6_start=None):
    flags = ("-march=vr4300", "-mabi=o64", "-mno-abicalls", "-fno-pic", "-G0")
    objects = []
    switches = ("-DHEAD6_LIFECYCLE=1",) if head6_start is not None else ()
    for filename in ("reuse_guest.c", "reuse_guest.S"):
        obj = out / (filename + ".o")
        tool(bin_dir, "gcc", *flags, *switches, "-Os", "-ffreestanding", "-Wall", "-Wextra",
             "-c", HERE / filename, "-o", obj)
        objects.append(obj)
    const = out / "reuse_layout.o"
    tool(bin_dir, "gcc", *flags, "-ffreestanding", "-I", HERE, "-x", "c", "-c", "-o", const, "-",
         input=source(layout).encode())
    script = out / "reuse.ld"
    script.write_text(f"SECTIONS {{ .payload {text:#x} : {{ *(.text*) *(.rodata*) *(.data*) *(.bss*) }} }}\n")
    mark = layout["mark_address"]
    symbols = SYMBOLS | {"reuse_mark_start": mark, "reuse_mark_end": mark + layout["mark_bytes"]}
    if head6_start is not None:
        symbols["head6_start_cold"] = head6_start
    links = [f"--defsym={name}={address:#x}" for name, address in symbols.items()]
    elf = out / "reuse-overlay.elf"
    tool(bin_dir, "ld", "-T", script, "-e", "reuse_start_hook", *links, "-o", elf, *objects, const)
    names = {fields[2]: int(fields[0], 16) for line in tool(bin_dir, "nm", elf).decode().splitlines()
             if len(fields := line.split()) == 3}
    if names["reuse_mark_start"] != mark or names["reuse_mark_end"] - mark != layout["mark_bytes"]:
        raise ValueError("the linked mark does not match the shared reuse layout")
    binary = out / "reuse.bin"
    tool(bin_dir, "objcopy", "-j", ".payload", "-O", "binary", elf, binary)
    data = binary.read_bytes()
    if text + len(data) > limit:
        raise ValueError("reuse overlay exceeds the reserved LOAD")
    return names, data


def jump(address):
    return jal(address) ^ 0x04000000


def reuse_spans(names):
    edits = {
        0x800017F4: (jal(SYMBOLS["reuse_open_mode"]), jal(names["reuse_start_hook"])),
        0x800277C4: (0x10A00064, jump(names["reuse_attention_hook"])),
        0x8002A6C8: (0x10400003, jump(names["reuse_table_hook"])),
        0x8002E800: (jal(SYMBOLS["reuse_close_reply"]), jal(names["reuse_finish_hook"])),
    }
    return [(address, word(before), word(after)) for address, (before, after) in edits.items()]


def build(base, out, bin_dir, layout, originals):
    digest = subprocess.check_output(["zhash", str(base / "full.z64")], text=True).split()[0]
    if digest != layout["source_image_zhash"]:
        raise ValueError("reuse layout belongs to a different base ROM")
    out.mkdir()
    names, data = payload(out, bin_dir, layout)
    spans = reuse_spans(names)
    spans.append((0x8002E6F4, word(0x34035800), word(0x34030000 | (TEXT & 0xffff))))
    reference = base / f"{STEM}.elf"
    linked = out / reference.name
    linked.write_bytes(add_load(apply_spans(reference.read_bytes(), spans), data, False))
    if tool(bin_dir, "nm", "-nS", linked) != tool(bin_dir, "nm", "-nS", reference):
        raise ValueError("an original symbol moved")
    marker = (originals / "build" / f"{STEM}.elf.stripped").read_bytes()[:44]
    for name in (f"{STEM}.z64", "full.z64"):
        rom = (base / name).read_bytes()
        start = rom.find(marker)
        if start < 0 or rom.find(marker, start + 1) != -1:
            raise ValueError("cannot locate the packed boot ELF")
        output = add_load(apply_spans(rom[start:], spans), data, True)
        (out / name).write_bytes(rom[:start] + output)
    print(f"Warm reuse: {len(data)} payload bytes, {len(spans)} checked patches, linked symbols fixed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("layout", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--originals", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--bin-dir", type=Path, default=DEFAULT_TOOLS)
    args = parser.parse_args()
    build(args.base, args.out, args.bin_dir, json.loads(args.layout.read_text()), args.originals)

# — t64-build (gpt-6.2-sol, medium)
