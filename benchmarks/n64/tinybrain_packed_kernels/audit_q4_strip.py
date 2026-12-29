"""Run on the build host. Check the linked code and the actual RSP images."""
import struct
from pathlib import Path


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def audit():
    elf = Path("obj/tinybrain_packed_kernels.elf").read_bytes()
    rom = Path("tinybrain_packed_kernels.z64").read_bytes()
    strip = Path("obj/q4_strip.bin").read_bytes()
    check(elf[:6] == b"\x7fELF\x01\x02", "expected big-endian ELF32")
    phoff = struct.unpack_from(">I", elf, 28)[0]
    stride, count = struct.unpack_from(">HH", elf, 42)
    segments = [struct.unpack_from(">8I", elf, phoff+i*stride) for i in range(count)]

    def at(addr, size):
        for typ, off, start, _, length, *_ in segments:
            if typ == 1 and start <= addr and addr+size <= start+length:
                i = off+addr-start
                return elf[i:i+size]
        raise ValueError(hex(addr))

    symbols = {}
    for row in Path("cpu.nm").read_text().splitlines():
        parts = row.split()
        if len(parts) in (3, 4):
            symbols.setdefault(parts[-1], []).append(
                (int(parts[0], 16), int(parts[1], 16) if len(parts) == 4 else 0))

    def image(tag, size):
        start, end = (symbols[f"tb_pk_{tag}_{name}"][0][0] for name in ("start", "end"))
        check(start % 8 == 0 and end-start == size, tag)
        blob = at(start, size)
        check(rom.count(blob) == 1, f"ROM {tag}")
        print(f"{tag} {start:08x}..{end:08x} bytes={size}")
        return blob

    tile = image("q4", 512)
    check(image("q4s", 832) == strip, "unexpected strip")
    check(strip[0x140:] == tile[:0x1f4]+bytes.fromhex("03e00008")+tile[0x1f8:]
          and tile[0x1f4:0x1f8] == bytes.fromhex("0000000d"), "affine body")
    check(strip[0x104:0x108] == bytes.fromhex("0000000d"), "final BREAK")
    check(len(symbols["q4s_raw"]) == 2, "lean and instrumented buffers")
    for start, length in symbols["q4s_raw"]:
        check(start % 16 == 0 and length == 1536+32, "raw guards")
        print(f"raw+guards {start:08x}..{start+length:08x}")

    stamps = 0
    for name in ("main", "q4s_run", "wait_sp", "transfer.constprop.0", "tb_pk_project",
                 "lean_project", "lean_project_q4_strip", "lean_project_q4_delayed",
                 "lean_drain", "reduce"):
        for addr, size in symbols[name]:
            code = at(addr, size)
            ticks = 0
            for i in range(0, size, 4):
                op = struct.unpack_from(">I", code, i)[0]
                if op & 0xffe0ffff == 0x40004800:  # MFC0 rt, Count
                    check(code[i+4:i+20] == bytes(16), f"Count gap {addr+i:x}")
                    ticks += 1
            print(f"{name} {addr:08x} size={size} count_sites={ticks}")
            if name in ("main", "wait_sp", "lean_project_q4_strip"):
                check(ticks > 0, name)
            stamps += ticks
    print(f"PASS Count_sites={stamps} gap=4 affine_entry=0x140 tile_delta=0x1f4:BREAK->JR_RA")


if __name__ == "__main__":
    audit()
