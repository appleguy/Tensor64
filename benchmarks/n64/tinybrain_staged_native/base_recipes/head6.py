"""Link the late single-read policy over the fixed Peak2 or Peak3 V6 overlay."""

import argparse
import math
from pathlib import Path
import struct

from idle_head import edits, profile
from rebuild import DEFAULT_INPUT, DEFAULT_TOOLS, HERE, STEM, apply_spans, jal, tool, word


TEXT, LIMIT = 0x807F4800, 0x807F5800
DIAG_TEXT = 0x807F4000
EMPTY_GAP_TEXT = 0x807F4600
ROM_PAYLOAD = 0xC1000
SYMBOLS = {
    "h6_front": 0x8009E0D4, "h6_early": 0x8009E0D0, "h6_reads": 0x8009E0DE,
    "h6_front_limit": 0x8009E0E4, "h6_back_limit": 0x8009E0E6,
    "h6_extra_open": 0x8009E0EC, "h6_gap_open": 0x80083B14, "h6_gap_made": 0x80083B08,
    "h6_base": 0x8029A1B4, "h6_sd_put": 0x8029A1B8, "h6_sd_done": 0x8029A1C8,
    "h6_pi_put": 0x8029A1BC, "h6_pi_done": 0x8029A1CC, "h6_pi_busy": 0x8029A1D0,
    "h6_posted": 0x802C1114, "h6_head": 0x802C1118, "h6_joined": 0x802C111C,
    "h6_phase": 0x802C52A0, "h6_rom_there": 0x8009E168, "h6_positions": 0x803B551C,
    "h6_controller": 0x802B0F00, "h6_calls": 0x802B0F28, "h6_stages": 0x802B0F30,
    "h6_armed": 0x802B0F34, "h6_restored": 0x802B0F38, "h6_retain": 0x8001C060,
    "h6_failure": 0x802B0F08, "h6_quiesced": 0x802B0F04,
    "h6_peek": 0x80001F60, "h6_poke": 0x8001E460, "h6_late_run": 0x80037CA0,
    "h6_disable_interrupts": 0x80001B60, "h6_enable_interrupts": 0x80001BA0,
    "h6_step_continue": 0x800010A8, "h6_drain_continue": 0x8001F2E8,
    "h6_queue_step": 0x800010A0,
    "h6_fetch_continue": 0x8002C2CC, "h6_peak_init": 0x807F5800, "h6_burst_post": 0x8002105C,
    "fprintf": 0x80010810, "_impure_ptr": 0x8009DF40, "_gp": 0x800A5C90,
}


def payload(out, bin_dir, values, *, text=TEXT, limit=LIMIT, extra_symbols=None):
    core, wrapper, linked = (out / filename for filename in ("head6.o", "head6-wrap.o", "head6.elf"))
    options = {k.upper(): v for k, v in values.items()}
    options.update(START_TICKS=math.ceil((257 + 120) * 46.875),
                   SECTOR_TICKS=math.ceil(512 / 45.24 * 46.875))
    flags = ["-march=vr4300", "-mabi=o64", "-mno-abicalls", "-fno-pic", "-G0"]
    defines = [f"-D{name}={value}" for name, value in options.items()]
    optimize = "-Os" if values.get("head6_empty_gap") else "-O2"
    tool(bin_dir, "gcc", *flags, optimize, "-ffreestanding", *defines, "-c", HERE / "head6.c", "-o", core)
    tool(bin_dir, "gcc", *flags, *defines, "-c", HERE / "head6.S", "-o", wrapper)
    script = out / "head6.ld"
    script.write_text(f"""SECTIONS {{
        .payload {text:#x} : {{ *(.text*) *(.rodata*) *(.data*) *(.bss*) }}
    }}
""")
    linked_symbols = SYMBOLS | (extra_symbols or {})
    symbols = [f"--defsym={name}={value:#x}" for name, value in linked_symbols.items()]
    tool(bin_dir, "ld", "-T", script, "-e", "head6_init_hook", *symbols, "-o", linked, wrapper, core)
    names = {fields[2]: int(fields[0], 16) for row in tool(bin_dir, "nm", linked).decode().splitlines()
             if len(fields := row.split()) == 3}
    binary = out / "head6.bin"
    tool(bin_dir, "objcopy", "-j", ".payload", "-O", "binary", linked, binary)
    data = binary.read_bytes()
    if text + len(data) > limit:
        raise ValueError(f"head6 needs {len(data)} bytes below Peak2/3")
    return names, data


def patch_words(names, values, *, text=TEXT):
    legacy_names = {
        "head_init": names["head6_init_hook"], "head_launch": names["head6_launch_hook"],
        "head_early": names["head6_output_hook"], "burst_shape": names["head6_burst_shape"],
    }
    skip = {0x8002E6E8, 0x8002E8EC, 0x8005D28C}
    spans = [(pc, before, after) for pc, before, after in
             edits(legacy_names, values | {"after_launch": True}) if pc not in skip]
    words = {
        0x8002E6E8: (jal(SYMBOLS["h6_peak_init"]), jal(names["head6_init_hook"])),
        0x8002E6F4: (0x34035800, 0x34030000 | (text & 0xffff)),
        0x800010A0: (0x27BDFFB8, jal(names["head6_step_hook"]) ^ 0x04000000),
        0x800010A4: (0xFFB00028, 0),
        0x8001F2E0: (0x27BDFF80, jal(names["head6_drain_hook"]) ^ 0x04000000),
        0x8001F2E4: (0xFFB30048, 0),
        0x8002E91C: (jal(SYMBOLS["fprintf"]), jal(names["head6_report_hook"])),
    }
    if values.get("head6_lifecycle"):
        # Preserve the bounds through every pv_fetch fallback and return normally.
        words[0x8002E13C] = (0x03E00008, jal(names["head6_retire_hook"]) ^ 0x04000000)
    if values.get("head6_empty_gap"):
        # er_join has already recorded Count and handled its own descriptors.
        words[0x800207B0] = (0xDFBF0030, jal(names["head6_gap_return"]) ^ 0x04000000)
        words[0x800207B4] = (0x03E00008, 0)
    return spans + [(pc, word(before), word(after)) for pc, (before, after) in words.items()]


def add_load(elf, data, packed, *, text=TEXT, packed_start=ROM_PAYLOAD):
    index = 3 if packed else 4
    header = 52 + 32 * index
    if struct.unpack_from(">HH", elf, 42) != (32, index) or any(elf[header:header + 32]):
        raise ValueError("unexpected Peak2/3 ELF LOAD table")
    peak_header = header - 32
    if struct.unpack_from(">I", elf, peak_header + 8)[0] != LIMIT:
        raise ValueError("Peak2/3 LOAD is missing")
    start = packed_start if packed else (len(elf) + 15) & ~15
    if packed:
        peak_start, _, _, peak_size = struct.unpack_from(">4I", elf, peak_header + 4)
        if (start < peak_start + peak_size or start + len(data) > len(elf)
                or any(elf[start:start + len(data)])):
            raise ValueError("head6 needs unused ROM bytes after the Peak2/3 LOAD")
    elf[header:header + 32] = elf[peak_header:header]
    elf.extend(bytes(max(0, start - len(elf))))
    elf[start:start + len(data)] = data
    struct.pack_into(">H", elf, 44, index + 1)
    struct.pack_into(">8I", elf, peak_header, 1, start, text, text, len(data), len(data), 7, 16)
    return elf


def build(base, plan, out, originals, bin_dir, *, diagnostic=False, empty_gap=False):
    out.mkdir()
    values = profile(plan)
    text = DIAG_TEXT if diagnostic else EMPTY_GAP_TEXT if empty_gap else TEXT
    if diagnostic:
        values["head6_diag"] = 1
    if empty_gap:
        values["head6_empty_gap"] = 1
    names, data = payload(out, bin_dir, values, text=text)
    spans = patch_words(names, values, text=text)
    reference = base / f"{STEM}.elf"
    image = out / reference.name
    image.write_bytes(add_load(apply_spans(reference.read_bytes(), spans), data, False, text=text))
    if tool(bin_dir, "nm", "-nS", image) != tool(bin_dir, "nm", "-nS", reference):
        raise ValueError("an original symbol moved")
    marker = (originals / "build" / f"{STEM}.elf.stripped").read_bytes()[:44]
    for name in (f"{STEM}.z64", "full.z64"):
        rom = (base / name).read_bytes()
        offset = rom.find(marker)
        if offset < 0 or rom.find(marker, offset + 1) != -1:
            raise ValueError("cannot locate the Peak2/3 boot ELF")
        output = add_load(apply_spans(rom[offset:], spans), data, True, text=text,
                          packed_start=0xC0950 if empty_gap else ROM_PAYLOAD)
        (out / name).write_bytes(rom[:offset] + output)
    print(f"Head6: {len(data)} payload bytes, {len(spans)} checked writes, linked symbols fixed")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--originals", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--bin-dir", type=Path, default=DEFAULT_TOOLS)
    parser.add_argument("--diagnostic", action="store_true")
    parser.add_argument("--empty-gap", action="store_true")
    args = parser.parse_args()
    build(args.base, args.plan, args.out, args.originals, args.bin_dir,
          diagnostic=args.diagnostic, empty_gap=args.empty_gap)

# — t64-build (gpt-6.2-sol, medium)
