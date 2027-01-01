"""Audit early VR4300 multiply separation in final big-endian N64 ELF bytes."""

import argparse
from collections import deque
from pathlib import Path
import re
import struct

from rebuild import DEFAULT_TOOLS, payload_offset, tool


MULTIPLY = {"mul.s", "mul.d", "mult", "multu", "dmult", "dmultu"}
LINE = re.compile(r"^\s*([\da-f]+):\s+([\da-f]{8})\s+(\S+)", re.MULTILINE)


def pair(text):
    return tuple(int(field, 0) for field in text.split(":", 1))


def disassembly(bin_dir, paths):
    listing = {}
    for path in paths:
        output = tool(bin_dir, "objdump", "-dz", path).decode()
        for pc, word, mnemonic in LINE.findall(output):
            listing[int(pc, 16)] = (int(word, 16), mnemonic)
    return listing


def targets(pc, word, indirect):
    """Return (after the slot, annul on fallthrough, return address)."""
    opcode, rs, rt, fn = word >> 26, word >> 21 & 31, word >> 16 & 31, word & 63
    if opcode in (2, 3):
        target = ((pc + 4) & 0xf0000000) | ((word & 0x03ffffff) << 2)
        return (target,), False, pc + 8 if opcode == 3 else None
    if opcode == 0 and fn in (8, 9):
        return (indirect.get(pc),), False, pc + 8 if fn == 9 and word >> 11 & 31 else None

    cop_branch = opcode in (16, 17, 18) and rs == 8
    regimm_branch = opcode == 1 and rt in (0, 1, 2, 3, 16, 17, 18, 19)
    if not (opcode in (4, 5, 6, 7, 20, 21, 22, 23) or cop_branch or regimm_branch):
        return None

    offset = (word & 0x7fff) - (word & 0x8000)
    target = pc + 4 + offset * 4
    likely = opcode in (20, 21, 22, 23) or ((cop_branch or regimm_branch) and bool(rt & 2))
    taken_only = (opcode in (4, 20) and rs == rt) or (regimm_branch and rs == 0 and rt & 1)
    fall_only = (opcode in (5, 21) and rs == rt) or (regimm_branch and rs == 0 and not rt & 1)
    after = (target,) if taken_only else (pc + 8,) if fall_only else (target, pc + 8)
    return after, likely, None


def audit(image, listing, ranges, jumps):
    def read(pc):
        return struct.unpack_from(">I", image, payload_offset(image, pc, 4))[0]

    def instruction(pc):
        actual = read(pc)
        expected, mnemonic = listing.get(pc, (None, None))
        if actual != expected or mnemonic.startswith((".", "0x")):
            raise ValueError(f"undecoded or unequal final instruction at {pc:#010x}: {actual:#010x}")
        return actual, mnemonic

    def selected(pc):
        return any(start <= pc < end for start, end in ranges)

    for start, _ in ranges:
        if instruction(start)[1] in MULTIPLY:
            raise ValueError(f"multiply at unchecked entry {start:#010x}")
    indirect = {pc: read(pointer) for pc, pointer in jumps}
    queue = deque((start, (), None) for start, _ in ranges)
    visited = set()
    multiplications = set()
    edges = set()
    while queue:
        pc, after_slot, previous_multiply = state = queue.popleft()
        if state in visited:
            continue
        visited.add(state)
        if pc is None:
            if previous_multiply is not None:
                raise ValueError(f"multiply at {previous_multiply:#010x} precedes unknown jump target")
            continue
        if not selected(pc) and not after_slot and previous_multiply is None:
            continue

        word, mnemonic = instruction(pc)
        is_multiply = mnemonic in MULTIPLY
        if previous_multiply is not None:
            edges.add((previous_multiply, pc))
            if is_multiply:
                raise ValueError(f"adjacent multiplies at {previous_multiply:#010x} and {pc:#010x}")
        if not selected(pc) and not after_slot:
            if is_multiply:
                raise ValueError(f"multiply at unchecked exit {pc:#010x}")
            continue
        if is_multiply:
            multiplications.add(pc)

        branch = targets(pc, word, indirect)
        if after_slot:
            if branch is not None:
                raise ValueError(f"control transfer in delay slot at {pc:#010x}")
            queue.extend((target, (), pc if is_multiply else None) for target in after_slot)
        elif branch is None:
            queue.append((pc + 4, (), pc if is_multiply else None))
        else:
            after, likely, resume = branch
            if likely:
                if pc + 8 in after:
                    queue.append((pc + 8, (), None))
                target = pc + 4 + ((word & 0x7fff) - (word & 0x8000)) * 4
                after = (target,) if target in after else ()
            if after:
                queue.append((pc + 4, after, None))
            if resume is not None:
                queue.append((resume, (), None))
    print(f"VR4300 multiply separation: {len(multiplications)} multiply sites, {len(edges)} successor edges")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("elf", type=Path)
    parser.add_argument("--listing-elf", action="append", default=[], type=Path)
    parser.add_argument("--range", required=True, action="append", type=pair, dest="ranges")
    parser.add_argument("--jump-table", action="append", default=[], type=pair, metavar="JUMP:POINTER")
    parser.add_argument("--bin-dir", type=Path, default=DEFAULT_TOOLS)
    args = parser.parse_args()
    if any(start % 4 or end % 4 or end <= start for start, end in args.ranges):
        parser.error("ranges must be aligned and non-empty")
    listing = disassembly(args.bin_dir, [args.elf, *args.listing_elf])
    audit(args.elf.read_bytes(), listing, args.ranges, args.jump_table)

# — t64-build (gpt-6.2-sol, medium)
