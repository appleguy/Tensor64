"""Run from the Mac build pin to verify that the audited ELF is in the ROM."""
from pathlib import Path
import re
import struct
import subprocess

PIN = Path(".")
GUEST = "v6_gate48"
TOOLCHAIN = Path.home()/".local/share/n64-toolchain/bin"


def load_segments(elf):
    entry, phoff = struct.unpack_from(">II",elf,24)
    entsize, count = struct.unpack_from(">HH",elf,42)
    segments = []
    for i in range(count):
        kind, off, va, _, size, mem, flags, _ = struct.unpack_from(
            ">8I",elf,phoff+i*entsize)
        if kind == 1:
            segments.append((va,mem,flags,elf[off:off+size]))
    return entry, segments


def check():
    rom = (PIN/f"{GUEST}.z64").read_bytes()
    path = PIN/"obj"/f"{GUEST}.elf"
    full = path.read_bytes()
    stripped = path.with_suffix(".elf.stripped").read_bytes()
    packed_symbols = path.with_suffix(".elf.sym").read_bytes()
    assert load_segments(full) == load_segments(stripped)
    assert load_segments(full)[0] == 0x80000400
    elf_offset = rom.index(stripped)
    symbols_offset = rom.index(packed_symbols)
    carrier = (PIN/"obj/carrier.bin").read_bytes()
    assert rom.find(carrier) == 0x81000
    assert len(carrier) == 0xa2b00-0x81000
    assert rom[0x94d00:0x9bc00] != rom[0x9bc00:0xa2b00]
    assert not any(rom[0x81000:0x94d00])
    donor = Path("../v6-body-scale-20261227/obj/q4.bin")
    assert (PIN/"obj/q4.bin").read_bytes() == donor.read_bytes()
    syms = subprocess.check_output(
        [TOOLCHAIN/"mips64-elf-nm","-n","-S",path], text=True)
    dump = subprocess.check_output(
        [TOOLCHAIN/"mips64-elf-objdump","-dz",path], text=True)
    instrs = {}
    for line in dump.splitlines():
        m = re.match(r"\s*([0-9a-f]+):\s+([0-9a-f]{8})\s+(\S+)\s*(.*)",line)
        if m:
            instrs[int(m[1],16)] = (int(m[2],16),m[3],m[4])
    print(f"entry=0x80000400 elf_rom_offset={elf_offset:#x} symbol_rom_offset={symbols_offset:#x}")
    print(f"carrier_rom_offset=0x81000 carrier_bytes={len(carrier)} rom_bytes={len(rom)} stock_q4_equal=1")
    print("B89=0x94d00..0x9bc00 B90=0x9bc00..0xa0000,0xa0000..0xa2b00")
    for name in ("main","sweep_slice","sweep","measure","issue_part","retire"):
        match = re.search(rf"^([0-9a-f]+) ([0-9a-f]+) [Tt] {name}$",syms,re.MULTILINE)
        addr,size = (int(word,16) for word in match.groups())
        reads = 0
        for at in range(addr,addr+size,4):
            _, op, args = instrs[at]
            assert op not in ("madd.s","msub.s","nmadd.s","nmsub.s")
            if op == "mfc0" and "c0_count" in args:
                reads += 1
                assert all(instrs[at+4*i][0] == 0 for i in range(1,5)), hex(at)
        if name != "sweep_slice":
            assert reads, name
        print(f"{name}={addr:#010x} bytes={size} hardened_count_reads={reads}")


if __name__ == "__main__":
    check()
