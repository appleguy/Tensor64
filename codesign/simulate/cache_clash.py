"""Loops in a linked N64 program that evict their own called functions from the instruction cache.

    python3 cache_clash.py new.dis [old.dis]      text from: mips64-elf-objdump -d --no-show-raw-insn program.elf

The VR4300 instruction cache is 16 KiB, direct mapped, 32-byte lines: addresses 0x4000 apart share a place.
For every loop that calls something, all lines of the loop and of everything it calls are laid on that cache.
A place wanted by two of them misses on every pass. With an old program, only clashes it did not have are shown.
How often a loop runs is not known here, and a called function counts whole, so a listed clash can be harmless.
"""
from __future__ import annotations

import re
import sys

SIZE, LINE = 0x4000, 32
HEAD = re.compile(r"^([0-9a-f]{8}) <(.+)>:$")
CODE = re.compile(r"^\s*([0-9a-f]{8}):\s+(\S+)\s*(.*)$")
TARGET = re.compile(r"(?:^|,)([0-9a-f]{8}) <")


def functions(lines):
    """name -> (first address, end address, [(address, operation, target or None)])"""
    out, name = {}, None
    for text in lines:
        text = text.rstrip()
        if head := HEAD.match(text):
            name = f"{head[2]}@{head[1]}"
            out[name] = []
        elif name and (code := CODE.match(text)):
            target = TARGET.search(code[3].replace("\t", ""))
            out[name].append((int(code[1], 16), code[2], int(target[1], 16) if target else None))
    return {name: (rows[0][0], rows[-1][0] + 4, rows) for name, rows in out.items() if rows}


def places(first, end):
    return {address % SIZE: address for address in range(first // LINE * LINE, end, LINE)}


def clashes(lines):
    """(function, loop start as offset, called function) -> places shared, loop against callee or callee against callee."""
    table = functions(lines)
    starts = {row[0]: name for name, row in table.items()}
    calls = {name: {starts[t] for _, op, t in row[2] if op in ("jal", "j", "b") and t in starts and starts[t] != name}
             for name, row in table.items()}

    def reach(names):
        seen, todo = set(), list(names)
        while todo:
            if (name := todo.pop()) not in seen:
                seen.add(name)
                todo += calls[name]
        return seen
    found = {}
    for name, (first, end, rows) in table.items():
        for address, op, target in rows:
            if not (op.startswith("b") and target is not None and first <= target <= address):
                continue
            direct = {starts[t] for a, o, t in rows if o == "jal" and t in starts and target <= a <= address} - {name}
            if not direct or len(every := reach(direct)) > 12:  # A loop that calls half the program is not a tight one.
                continue
            parts = {"the loop": places(target, address + 8)}
            parts.update({other: places(*table[other][:2]) for other in sorted(every)})
            names = list(parts)
            for i, left in enumerate(names):
                for right in names[i + 1:]:
                    shared = [p for p in parts[left].keys() & parts[right].keys() if parts[left][p] != parts[right][p]]
                    if shared:
                        plain = [x.split("@")[0] for x in (name, left, right)]
                        found[plain[0], target - first, plain[1], plain[2]] = len(shared), address + 8 - target, target
    return found


def main(new, old=None):
    with open(new) as file:
        now = clashes(file)
    before = {}
    if old:
        with open(old) as file:
            before = clashes(file)
    rows = [(size, key, count, at) for key, (count, size, at) in now.items() if count > before.get(key, (0,))[0]]
    for size, (name, _, left, right), count, at in sorted(rows):
        print(f"{name} loop at {at:08x}, {size} B: {left} and {right} share {count} cache lines")
    print(f"{len(rows)} clashes" + (" not in the old program" if old else ""))
    return bool(rows)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
