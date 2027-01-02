"""What a program's addresses cost in the CPU's two caches, from one recording of the real program.

    python3 line_tape.py MACHINE.json TAPE [OLD.sym NEW.sym]      *.sym: mips64-elf-nm -S -n program.elf

The tape holds every code line (32 B) and data line (16 B) the CPU touched, in order, with who else was busy and which
turns of a loop were only waiting. Replaying it through both direct-mapped caches gives the exact refills at the
recorded addresses, or at any others. A refill during a wait is counted but costs nothing: the wait ends when the
device does. So the cost belongs to CPU work, and the planner's own schedule decides what of it reaches the reply.
Freezing the recorded waits instead gave the preload pair of Dec 31 the wrong sign.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUSY = "solo", "sp", "pi", "both"          # the tape's two bits: RSP copy, card or cartridge transfer
KINDS = {"code": "i_refill", "data": "d_refill", "writeback": "d_writeback"}


def program(folder):
    """The compiled replay, beside the tape, rebuilt when its source is newer."""
    source, made = HERE / "line_tape.c", Path(folder) / "line_tape"
    if not made.exists() or made.stat().st_mtime < source.stat().st_mtime:
        subprocess.run(["cc", "-O3", "-o", str(made), str(source)], check=True)
    return made


def symbols(text):
    """nm -S -n output -> {(name, copy number): (physical address, size)}"""
    found, copies = {}, {}
    for row in text.splitlines():
        cells = row.split()
        if len(cells) != 4:
            continue
        name = cells[3]
        copies[name] = copies.get(name, -1) + 1
        found[name, copies[name]] = int(cells[0][-8:], 16) & 0x1fffffff, int(cells[1], 16)
    return found


def moves(old, new):
    """Rows (old first, old end, new first) for everything both programs have, moved or not."""
    return [(a, a + size, new[key][0]) for key, (a, size) in old.items() if key in new and new[key][0] != a]


def replay(tape, rows=(), *, run=None):
    command = [str(run or program(Path(tape).parent)), str(tape)]
    if rows:
        listing = Path(str(tape) + ".map")
        listing.write_text("".join(f"{a:x} {b:x} {c:x}\n" for a, b, c in rows))
        command.append(str(listing))
    return json.loads(subprocess.run(command, check=True, capture_output=True, text=True).stdout)


def price(part, table):
    """(low, middle, high) ms of CPU work one part of the tape spends on refills, and the waits' share that is free."""
    def total(group):
        return [sum(part[group][kind][k] * table[f"{key}.{busy}"][edge] for kind, key in KINDS.items()
                    for k, busy in enumerate(BUSY)) / 1e6 for edge in ("lo_ns", "ns", "hi_ns")]
    work, interrupt, wait = total("work"), total("interrupt"), total("wait")
    return [a + b for a, b in zip(work, interrupt)], wait


def owners(symbols):
    """physical address -> name"""
    import bisect
    rows = sorted((a, a + size, name) for (name, _), (a, size) in symbols.items() if size)
    first = [row[0] for row in rows]

    def find(address):
        k = bisect.bisect_right(first, address) - 1
        return rows[k][2] if k >= 0 and address < rows[k][1] else f"{address:x}"
    return find


def main(machine, tape, old=None, new=None):
    table = json.loads(Path(machine).read_text())["layout_prices"]
    before = replay(tape)
    was = symbols(Path(old).read_text()) if old else {}
    after = replay(tape, moves(was, symbols(Path(new).read_text()))) if new else None
    for k, part in enumerate(before["parts"]):
        cost, free = price(part, table)
        line = f"part {k}: {part['ms']:9.1f} ms, refills cost {cost[1]:8.2f} ms of CPU work ({cost[0]:.1f} to {cost[2]:.1f}), {free[1]:.2f} more only while waiting"
        if after:
            moved, _ = price(after["parts"][k], table)
            line += f"; at the new addresses {moved[1]:.2f} ({moved[1] - cost[1]:+.2f})"
        print(line)
    if was:
        name = owners(was)
        for kind, width in ("code", 32), ("data", 16):
            sums = {}
            for a, b, count in (after or before)[kind + "_pairs"]:
                key = name(a * width), name(b * width)
                sums[key] = sums.get(key, 0) + count
            for (a, b), count in sorted(sums.items(), key=lambda row: -row[1])[:6]:
                print(f"  {kind}: {a} evicts {b} {count} times")


if __name__ == "__main__":
    main(*sys.argv[1:])


def memory_accesses(tape, *, part=0, work_only=False):
    """Yield one tape part in event_memory format.

    Tape addresses identify lines, so stores omit their byte masks. Supply
    a separate in-cache time and optionally add gaps from a timed recording.
    work_only drops recorded polls/interrupts when the caller models those
    paths separately. Background busy bits never supply bus timing.
    """
    from array import array
    from gzip import open as gzip_open

    tape = Path(tape)
    with (gzip_open(tape, "rb") if tape.suffix == ".gz" else tape.open("rb")) as file:
        words = array("I")
        words.frombytes(file.read())
    if sys.byteorder == "big":
        words.byteswap()
    idle = bytearray(len(words))
    i = 0
    while i < len(words):
        word = words[i]
        if word >> 30 == 3:
            kind, value = (word >> 27) & 7, word & 0x7FFFFFF
            if kind == 0 and value <= i:
                idle[i - value:i] = b"\x01" * value
            if kind == 3:
                i += 1
        i += 1
    at = i = 0
    while i < len(words):
        word = words[i]
        waiting = idle[i]
        interrupt = word >> 30 != 3 and (word >> 27) & 1
        access = None
        if word >> 30 == 3:
            kind = (word >> 27) & 7
            if kind == 2:
                at += 1
            elif kind == 3:
                i += 1
                payload = words[i]
                access = {"op": "cache", "opcode": payload >> 27,
                          "address": (payload & 0x7FFFF) * 16}
        else:
            op = ("fetch", "read", "write")[word >> 30]
            access = {"op": op, "address": (word & 0x7FFFF) * (32 if op == "fetch" else 16)}
        if at == part and access and (not work_only or not (waiting or interrupt)):
            yield access
        if at > part:
            return
        i += 1
