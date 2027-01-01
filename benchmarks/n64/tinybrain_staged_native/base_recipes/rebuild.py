"""Rebuild the two fixed-address V6 bases from archived ComboA Joint2 inputs."""

import argparse
from pathlib import Path
import struct
import subprocess

from sites import EARLY_WORDS, SYMBOLS, strip_patches


HERE = Path(__file__).resolve().parent
STEM = "tinybrain_joint_whole_v6_q6d"
DEFAULT_INPUT = Path("/Volumes/NVM/T64-build/t64-kernels-scout-ax-comboa-joint2")
DEFAULT_TOOLS = Path("/Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain/bin")


def tool(bin_dir, name, *args, **kwargs):
    return subprocess.check_output([bin_dir / f"mips64-elf-{name}", *args], **kwargs)


def payload_offset(elf, address, size):
    phoff = struct.unpack_from(">I", elf, 28)[0]
    stride, count = struct.unpack_from(">HH", elf, 42)
    offsets = []
    for index in range(count):
        kind, offset, start, _, filesz = struct.unpack_from(">5I", elf, phoff + index * stride)
        if kind == 1 and start <= address and address + size <= start + filesz:
            offsets.append(offset + address - start)
    if len(offsets) != 1:
        raise ValueError(f"expected one file-backed ELF range for {address:#x} + {size}")
    return offsets[0]


def word(value):
    return struct.pack(">I", value)


def jal(target):
    return 0x0C000000 | ((target & 0x0FFFFFFF) >> 2)


def apply_spans(elf, spans):
    edits = sorted((payload_offset(elf, address, len(old)), address, old, new)
                   for address, old, new in spans)
    result = bytearray(elf)
    previous_end = 0
    for offset, address, old, new in edits:
        end = offset + len(old)
        if offset < previous_end or len(old) != len(new) or elf[offset:end] != old:
            raise ValueError(f"unexpected old bytes or overlapping edit at {address:#x}")
        result[offset:end] = new
        previous_end = end
    return result


def assemble(bin_dir, build_dir, source, gaps, symbols, entry):
    obj = build_dir / f"{source}.o"
    elf = build_dir / f"{source}.elf"
    tool(bin_dir, "as", "-EB", "-mabi=32", "--fatal-warnings", "-o", obj, HERE / f"{source}.S")
    sections = [f"--section-start={name}={start:#x}" for name, (start, _) in gaps.items()]
    definitions = [f"--defsym={name}={address:#x}" for name, address in symbols.items()]
    tool(bin_dir, "ld", *sections, *definitions, "-e", entry, "-o", elf, obj)
    names = {
        row[2]: int(row[0], 16)
        for line in tool(bin_dir, "nm", elf).decode().splitlines()
        if len(row := line.split()) == 3
    }
    spans = []
    for section, (start, end) in gaps.items():
        binary = build_dir / f"{source}-{section[1:]}.bin"
        tool(bin_dir, "objcopy", "-j", section, "-O", "binary", elf, binary)
        body = binary.read_bytes()
        if len(body) > end - start:
            raise ValueError(f"{source}{section} exceeds the space at {start:#x}")
        spans.append((start, bytes(len(body)), body))
    return names, spans


def early_a(bin_dir, build_dir):
    names, spans = assemble(
        bin_dir, build_dir, "early_a", {".text": (0x800016C0, 0x80001B60)},
        {"a_peek": 0x800020A0, "a_poke": 0x8001F960, "a_fail": 0x8001D100,
         "a_epoch": 0x80041320, "a_command": 0x8001FAA0, "a_mapping": 0x8001FDE0},
        "open_mode",
    )
    words = EARLY_WORDS | {
        0x800293CC: (0x0C000828, jal(names["begin_before_image"])),
        0x8002A738: (0x24060001, 0x1000FA82),
        0x8002A138: (0x24035B00, 0x24035B06),
        0x8002A144: (0x0C000828, jal(names["check_empty"])),
        0x8002A1B0: (0x0C007E58, 0),
        0x8002A1E0: (0x0C007E58, 0),
        0x8002A1E8: (0x0C000828, jal(names["open_status"])),
    }
    return spans + [(address, word(old), word(new)) for address, (old, new) in words.items()]


def branch(at, instruction, target):
    displacement = (target - at - 4) // 4
    if target & 3 or not -32768 <= displacement < 32768:
        raise ValueError(f"invalid branch from {at:#x} to {target:#x}")
    return (instruction & 0xFFFF0000) | (displacement & 0xFFFF)


def claim3speed(bin_dir, build_dir):
    calls = SYMBOLS | {
        "a_read_checked": 0x80002298,
        "a_read_failed": 0x800023D0,
        "a_take_landing": 0x80003468,
        "a_take_failed": 0x800035A8,
        "a_retain": 0x8001D100,
        "a_fold_tail": 0x800449A0,
        "a_release": 0x8002ACE0,
        "a_give_landing": 0x80004A00,
        "a_projection_abort": 0x80007760,
        "a_drain": 0x80027040,
        "a_beside": 0x800393A0,
    }
    names, spans = assemble(
        bin_dir, build_dir, "claim3speed",
        {".text": (0x80001880, 0x80001B60), ".q6release": (0x80004980, 0x80004A00)},
        calls, "a_init_strip",
    )
    words = strip_patches(names, jal)
    words[0x8002E6F4] = (0x34038000, 0x34037000)  # Reserve the upper 4 KiB.
    for at, old, label in (
        (0x80002290, 0x14E3004F, "q6_read_index"),
        (0x80002C18, 0x14400263, "q6_take_ready"),
    ):
        words[at] = old, branch(at, old, names[label])
    for at, old, label in (
        (0x80007FB8, "a_fold_tail", "q6_packet_end"),
        (0x80007FD0, "a_release", "q6_release"),
        (0x80007768, "a_drain", "q6_abort_drain"),
        (0x80006DE4, "a_beside", "q6_post_fold"),
    ):
        words[at] = jal(calls[old]), jal(names[label])
    return spans + [(address, word(old), word(new)) for address, (old, new) in words.items()]


def rebuild(base, destination, bin_dir, inputs):
    dest = destination.resolve()
    dest.mkdir()
    early = early_a(bin_dir, dest)
    overlay = claim3speed(bin_dir, dest) if base == "claim3speed" else []
    elf_path = inputs / "build" / f"{STEM}.elf"
    elf = apply_spans(apply_spans(elf_path.read_bytes(), early), overlay)
    elf_out = dest / elf_path.name
    elf_out.write_bytes(elf)
    if tool(bin_dir, "nm", "-nS", elf_out) != tool(bin_dir, "nm", "-nS", elf_path):
        raise ValueError("a linked symbol moved")
    stripped = (inputs / "build" / f"{STEM}.elf.stripped").read_bytes()
    patched = apply_spans(apply_spans(stripped, early), overlay)
    for name in (f"{STEM}.z64", "full.z64"):
        rom = (inputs / name).read_bytes()
        offset = rom.find(stripped)
        if rom[0x10:0x18] != bytes(8) or offset < 0 or rom.find(stripped, offset + 1) >= 0:
            raise ValueError(f"unexpected boot header or embedded ELF in {name}")
        (dest / name).write_bytes(rom[:offset] + patched + rom[offset + len(stripped):])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", choices=("early-a", "claim3speed"))
    parser.add_argument("output", type=Path, help="new output directory")
    parser.add_argument("--inputs", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--bin-dir", type=Path, default=DEFAULT_TOOLS)
    args = parser.parse_args()
    rebuild(args.base, args.output, args.bin_dir, args.inputs)

# — t64-build (gpt-6.2-sol, medium)
