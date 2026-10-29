#!/usr/bin/env python3
"""HOST check of activation effective addresses in the linked RSP instructions.

This evaluates only the scalar address expression before LQV. It does not
execute RSP arithmetic, model timing, or claim EMU/SIM/PHYS equivalence.
The linked MP_STATE symbol matters: RSPQ reserves DMEM before the overlay.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import struct


def elf_sections_and_symbols(path: Path) -> tuple[dict[str, bytes], dict[str, int]]:
    raw = path.read_bytes()
    assert raw[:6] == b"\x7fELF\x01\x02", "expected ELF32 big endian"
    shoff = struct.unpack_from(">I", raw, 32)[0]
    entsize, count, names_index = struct.unpack_from(">HHH", raw, 46)
    headers = [struct.unpack_from(">10I", raw, shoff + i * entsize) for i in range(count)]

    def contents(header: tuple[int, ...]) -> bytes:
        return raw[header[4]:header[4] + header[5]]

    def string(table: bytes, index: int) -> str:
        return table[index:table.index(b"\0", index)].decode("ascii")

    names = contents(headers[names_index])
    sections = {string(names, h[0]): contents(h) for h in headers}
    symbols = {}
    for header in headers:
        if header[1] != 2:  # SHT_SYMTAB
            continue
        table = contents(headers[header[6]])
        for offset in range(header[4], header[4] + header[5], header[9]):
            name, value = struct.unpack_from(">II", raw, offset)
            symbols[string(table, name)] = value
    return sections, symbols


def shift(rd: int, rt: int, amount: int) -> int:
    return (rt << 16) | (rd << 11) | (amount << 6)


def activation_load_bases(text: bytes, position: int, column_slice: int) -> list[int]:
    words = struct.unpack(f">{len(text) // 4}I", text)
    starts = [i for i in range(len(words) - 1)
              if words[i:i + 2] == (shift(8, 21, 7), shift(9, 20, 5))]
    assert len(starts) == 2, "expected one activation address expression for A and S"
    bases = []
    for start in starts:
        regs = [0] * 32
        regs[21], regs[20] = position, column_slice
        for word in words[start:start + 12]:
            op, rs, rt = word >> 26, (word >> 21) & 31, (word >> 16) & 31
            rd, amount, function = (word >> 11) & 31, (word >> 6) & 31, word & 63
            if op == 0x32:  # LWC2 / LQV
                assert rs == 25 and rt == 16 and word & 0xffff == 0x2000
                bases.append(regs[rs] & 0xfff)
                break
            if op == 0 and function == 0:
                regs[rd] = regs[rt] << amount
            elif op == 0 and function == 0x21:
                regs[rd] = regs[rs] + regs[rt]
            elif op == 9:
                immediate = struct.unpack(">h", struct.pack(">H", word & 0xffff))[0]
                regs[rt] = regs[rs] + immediate
            else:
                raise AssertionError(f"unhandled activation address instruction {word:08x}")
            regs[0] = 0
        else:
            raise AssertionError("no activation LQV after address expression")
    return bases


def check(path: Path) -> int:
    sections, symbols = elf_sections_and_symbols(path)
    state_base = symbols["MP_STATE"] & 0xfff
    assert state_base != 0, "regression requires the real relocated RSPQ state"
    # Distinct signed halfwords at every address distinguish a displaced window.
    dmem = b"".join(struct.pack(">h", i - 1024) for i in range(2048))
    checks = 0
    for m in (1, 2, 4, 8):
        for position in range(m):
            for column_slice in range(4):
                expected = state_base + position * 128 + column_slice * 32
                for base in activation_load_bases(sections[".text"], position, column_slice):
                    assert base == expected, (
                        f"{path.name}: M={m} p={position} slice={column_slice}: "
                        f"LQV activation address 0x{base:03x} != MP_ACT-relative "
                        f"0x{expected:03x} (MP_STATE=0x{state_base:03x})")
                    assert dmem[base:base + 32] == dmem[expected:expected + 32]
                    checks += 1
    return checks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rsp-elf", type=Path, action="append", required=True)
    args = parser.parse_args()
    for path in args.rsp_elf:
        count = check(path)
        print(f"PASS HOST {path.name}: {count} linked A/S activation-address checks, M=1/2/4/8")


if __name__ == "__main__":
    main()
