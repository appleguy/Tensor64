"""Bind the same 416 exact byte sequences at page and intra-page addresses."""

import hashlib
import struct
import sys
from pathlib import Path

BASE = 0x10000000
SIZE = 0x3700000
PAGES = range(17, 433)
STIMULUS = "8bf4a9f0c7840e4d9a97bdef5c59a41ae1d2887f633e6862055a9fdcccc376d8"
HISTORIC = "a9e933cabd91fdaabe49f79068d257e17e601ce8ffbd622b4e6fd0ca51a58ca5"


def digest(a):
    return hashlib.sha256(a).hexdigest()


def need(cond, why):
    if not cond:
        raise ValueError(why)


def windows(rom, interior=0):
    r = b"".join(
        rom[(j << 17) + interior - 24 : (j << 17) + interior + 40] for j in PAGES
    )
    need(digest(r) == STIMULUS, "wrong page/contents")
    return r


def validate(rom):
    need(len(rom) == SIZE and rom[:4] == b"\x80\x37\x12\x40", "ROM media")
    need(rom[:0x100000].count(b"PIT,START,1,E3fix-ceea59df,") == 1, "program")
    bank = windows(rom)
    need(
        windows(rom, 4096) == bank and rom[:0x100000].count(bank) == 1,
        "inconsistent witnesses",
    )
    # No unintentional source model outside the measured windows.
    last = 0x100000
    for j in PAGES:
        for ofs in (0, 4096):
            pos = (j << 17) + ofs - 24
            need(rom.count(0, last, pos) == pos - last, "padding")
            last = pos + 64
    need(rom.count(0, last, SIZE) == SIZE - last, "tail")


def image(program):
    need(0 < len(program) < 0x100000, "overlap")
    bank = (Path(__file__).with_name("windows.bin")).read_bytes()
    need(digest(bank) == STIMULUS, "windows input")
    rom = bytearray(SIZE)
    rom[: len(program)] = program
    for i, j in enumerate(PAGES):
        for ofs in (0, 4096):
            pos = (j << 17) + ofs - 24
            rom[pos : pos + 64] = bank[64 * i : 64 * (i + 1)]
    validate(rom)
    return bytes(rom)


# LAT=5, PGS=15. Each pair is the raw pulse and release field.
SERIES = {
    "aperture": ((3, 0), (3, 1), (5, 0), (5, 1)),
    "balance": ((3, 1), (4, 0), (4, 1), (5, 0)),
    "pulse": ((3, 2), (4, 1), (3, 3), (4, 2)),
}


def modes(series):
    return tuple((r << 24) | (15 << 16) | (p << 8) | 5 for p, r in SERIES[series])


def emit(folder, bank, series):
    values = ",".join(f"0x{word:08x}u" for word in modes(series))
    (folder / "timing.h").write_text(
        "static const uint32_t mode[4]={" + values + "};\n"
    )
    (folder / "windows.bin").write_bytes(bank)
    lanes = ",".join(
        "{" + ",".join(f"0x{v:08x}u" for v in row) + "}\n"
        for row in struct.iter_unpack(">16I", bank)
    )
    (folder / "witness.h").write_text(
        '#define PIT_SOURCE "'
        + digest(bank)
        + '"\nstatic const uint32_t pit_want[416][16]={\n'
        + lanes
        + "};\n"
    )


def prepare(src, series):
    rom = Path(src).read_bytes()
    need(digest(rom) == HISTORIC, "original physical mode one file")
    bank = windows(rom)
    emit(Path(__file__).parent, bank, series)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "prepare" and sys.argv[3] in SERIES:
        prepare(sys.argv[2], sys.argv[3])
    elif len(sys.argv) == 3 and sys.argv[1] != "prepare":
        b = image(Path(sys.argv[1]).read_bytes())
        Path(sys.argv[2]).write_bytes(b)
        print("PIT", len(b), digest(b))
    else:
        sys.exit(
            "usage: layout.py prepare INPUT.z64 {aperture,balance,pulse} | layout.py PROGRAM.z64 OUTPUT.z64"
        )
