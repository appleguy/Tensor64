"""Overlay direct packed-router reads on the fixed-address V6 guest."""

import argparse
import json
from pathlib import Path
import struct

from rebuild import DEFAULT_INPUT, DEFAULT_TOOLS, HERE, STEM, apply_spans, jal, payload_offset, tool, word


ENTRY = 0x80047300
OLD_STEP = 0x80046DA0
ROUTERS = 12
NATIVE_LBA = 15668224
PACKED_BYTES = 36912
SECTOR = 512
TRANSFER_SECTORS = (PACKED_BYTES + SECTOR - 1) // SECTOR
CARD_FILE = "/T64/T64V6RN.BIN"
CARD_FILE_ZHASH = "fdf8780cddce27c0c41eee06d5f5173884e31ec0afc78301e75bb1286957652d"
CARD_FILE_SECTORS = ROUTERS * TRANSFER_SECTORS + 25 * 6
SYMBOLS = {
    "rr_extents": ("jd_extents", 0x80073280),
    "rr_active": ("jd_active", 0x8009E184),
    "rr_store": ("jd_store", 0x802C53C0),
    "rr_home": ("jd_home", 0x802C52F0),
    "rr_ready": ("jd_ready", 0x802C5388),
    "rr_packed": ("rt_packed", 0x803B5800),
    "rr_count": ("jd_packed", 0x8009E17C),
    "rr_chunks": ("jd_chunks", 0x8009E180),
    "rr_native": ("native", 0x803B4C58),
    "rr_grant": ("jn_transport_grant", 0x80026960),
    "rr_account": ("jd_account", 0x8002E520),
}


def branch(pc, target):
    return 0x10000000 | (((target - pc - 4) // 4) & 0xFFFF)


def card_lba_from_receipt(path):
    receipt = json.loads(path.read_text())
    extent = receipt["extent"]
    mapping = receipt["mapping"]
    start = extent["start_lba"]
    if (receipt["status"] != "complete" or receipt["phase"] != "done"
            or receipt["target"] != CARD_FILE or receipt["absent_before"] is not True
            or mapping["released"] is not True or mapping["bytes"] != CARD_FILE_SECTORS * SECTOR
            or mapping["sector"] != 0 or mapping["spc"] != 256 or mapping["zhash"] != CARD_FILE_ZHASH
            or extent["sectors"] != CARD_FILE_SECTORS
            or mapping["runs"] != [[start, CARD_FILE_SECTORS]]
            or type(start) is not int or not 2048 <= start <= 238283304 - CARD_FILE_SECTORS):
        raise ValueError("expected the verified contiguous router/norm exFAT placement")
    return start


def build(base, out, originals, bin_dir, card_lba):
    if card_lba:
        end = card_lba + CARD_FILE_SECTORS
        active = ((15668224, 16135776), (16136448, 16616490),
                  (18370304, 18795968), (19491328, 19532705))
        if not 2048 <= card_lba < end <= 1 << 32 or any(
                card_lba < stop and first < end for first, stop in active):
            raise ValueError("router extent overlaps an active card view or lies outside the LBA range")
    old_elf = base / f"{STEM}.elf"
    old = old_elf.read_bytes()
    names = tool(bin_dir, "nm", "-nS", old_elf)
    symbols = {}
    for line in names.decode().splitlines():
        fields = line.split()
        if len(fields) == 4:
            address, size, _, name = fields
            symbols[name] = int(address, 16), int(size, 16)
    for name, expected in SYMBOLS.values():
        if symbols[name][0] != expected:
            raise ValueError(f"unexpected address for {name}")
    if symbols["tb_pk_router_pack"] != (ENTRY, 0x608) or symbols["tb_pk_router_pack_step"] != (OLD_STEP, 0x554):
        raise ValueError("unexpected packer text spans")

    out.mkdir()
    obj, linked, binary = (out / name for name in ("router-ready.o", "router-ready.elf", "router-ready.bin"))
    tool(bin_dir, "gcc", "-march=vr4300", "-mabi=o64", "-mno-abicalls", "-fno-pic",
         "-G0", "-O2", "-ffreestanding", f"-DROUTER_CARD_LBA={card_lba}u",
         "-c", HERE / "router_ready.c", "-o", obj)
    defs = [f"--defsym={alias}={address:#x}" for alias, (_, address) in SYMBOLS.items()]
    tool(bin_dir, "ld", "-Ttext", f"{ENTRY:#x}", "-e", "router_ready",
         "--defsym=rr_original_card=0x8001cfe0", *defs, "-o", linked, obj)
    tool(bin_dir, "objcopy", "-j", ".text", "-O", "binary", linked, binary)
    linked_names = {name: int(addr, 16) for line in tool(bin_dir, "nm", linked).decode().splitlines()
                    if len(fields := line.split()) == 3 for addr, _, name in [fields]}
    code = binary.read_bytes()
    if len(code) > 0x608 or not ENTRY <= linked_names["router_ready"] < ENTRY + len(code):
        raise ValueError("router replacement must fit at the original pack entry")

    edits = [
        (0x80036980, jal(0x80031720), jal(linked_names["router_ready"])),
        (0x80039968, jal(0x80031720), jal(linked_names["router_ready"])),
        (0x80036994, 0x3C15803B, branch(0x80036994, 0x80036A9C)),
        (0x80036998, 0x8EA45568, 0),
        (0x8003997C, 0x10530016, branch(0x8003997C, 0x800399D8)),
        (0x800394A8, 0x1440FFEE, branch(0x800394A8, 0x80039464)),
        (0x800394AC, 0x3C03803B, 0),
    ]
    if card_lba:
        edits.append((0x80023520, jal(0x8001CFE0), jal(linked_names["router_card"])))
    spans = [(pc, word(before), word(after)) for pc, before, after in edits]
    for pc, size, replace in ((ENTRY, 0x608, code), (OLD_STEP, 0x554, bytes.fromhex("03e000082402ffff"))):
        location = payload_offset(old, pc, size)
        spans.append((pc, old[location:location+size], replace.ljust(size, b"\x00")))

    image = out / old_elf.name
    image.write_bytes(apply_spans(old, spans))
    if tool(bin_dir, "nm", "-nS", image) != names:
        raise ValueError("an original symbol moved")
    marker = (originals / "build" / f"{STEM}.elf.stripped").read_bytes()[:44]
    for name in (f"{STEM}.z64", "full.z64"):
        rom = (base / name).read_bytes()
        offset = rom.find(marker)
        if offset < 0 or rom.find(marker, offset + 1) != -1:
            raise ValueError("cannot locate the boot ELF")
        (out / name).write_bytes(rom[:offset] + apply_spans(rom[offset:], spans))

    extents = []
    table = payload_offset(old, SYMBOLS["rr_extents"][1], ROUTERS * 16)
    for layer, (offset, size, _, _) in enumerate(struct.iter_unpack(">4I", old[table:table+ROUTERS*16])):
        first = (offset + SECTOR - 1) // SECTOR
        if size != 73728 or (first + TRANSFER_SECTORS) * SECTOR > offset + size:
            raise ValueError(f"router {layer} no longer has room for its packed card sectors")
        lba = card_lba + layer * TRANSFER_SECTORS if card_lba else NATIVE_LBA + first
        extents.append(dict(layer=layer, original_offset=offset, lba=lba,
                            sectors=TRANSFER_SECTORS, valid_bytes=PACKED_BYTES))
    (out / "router-card.json").write_text(json.dumps(extents, indent=2) + "\n")
    print(f"Packed router guest: {len(code)} bytes in place, original symbols fixed, 12 direct DMA destinations")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--originals", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--bin-dir", type=Path, default=DEFAULT_TOOLS)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--card-placement", type=Path, help="verified operator placement.json")
    source.add_argument("--emulator-lba", type=lambda value: int(value, 0), default=0,
                        help="alternate router LBA on an emulated card only")
    args = parser.parse_args()
    lba = card_lba_from_receipt(args.card_placement) if args.card_placement else args.emulator_lba
    build(args.base, args.out, args.originals, args.bin_dir, lba)

# — t64-build (gpt-6.2-sol, medium)
