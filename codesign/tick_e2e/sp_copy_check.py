"""sp_copy_check.py BUILD.elf (or a words .inc): two hardware rules for copies an RSP program starts, checked on the linked words.

Exit 1 when a program breaks a rule. Emulators show neither fault.
Rule 1 (confirmed on the console, flow-u against flow-x, Dec 31): the instruction executed right
after a write of DMA_READ or DMA_WRITE must not write DMA_SPADDR; the running copy may take it.
Rule 2 (documented by n64brew and libdragon, NOT measured yet): DMA_FULL clears about 10 cycles
before the running copy has landed. A load of its last bytes right after the wait reads old data.
A third wait is known: DMA_SPADDR read and compared with a place inside the queued copy, which it can
only reach once the running copy is over (n64brew: reads give the running copy's place; on the console 8 bytes into it was enough in 12,288 of 12,288 rounds).
Assumed: 8 bytes land a cycle, in order; the program runs at its fastest (one scalar instruction a
cycle, vector instructions free). Both make the check strict.

The walk follows every branch from the start of each program with the constants it can prove.
With --margins it also lists, smallest first, how early each flag may clear before a load reads old
data, how many instructions follow a copy length before its address registers change, and every load
or store that touches a copy no wait has finished.
A wait it cannot reach or a copy whose place it cannot prove is listed as NOT PROVEN, never as passed.
"""
from collections import Counter, deque
from dataclasses import dataclass, field
from pathlib import Path
import re
import struct
import sys

SPADDR, RAMADDR, READ, WRITE, STATUS, FULL, BUSY = range(7)
EARLY = 26      # cycles between DMA_FULL clearing and the last bytes: worst of 18,432 console rounds, 12-31 (documented: 10)
BEAT = 8        # bytes a cycle, assumed
WATCH = 64      # cycles after a wait in which margins are taken
WIDEN = 48      # states kept per instruction before differing registers become unknown
VSIZE = {0: 1, 1: 2, 2: 4, 3: 8, 4: 16, 5: 16, 6: 8, 7: 8, 8: 16, 9: 16, 11: 16}
M = 0xffffffff


@dataclass
class Report:
    fails: dict = field(default_factory=dict)      # (rule, instruction index) -> text
    unproven: dict = field(default_factory=dict)
    waits: int = 0
    reached: set = field(default_factory=set)
    early: dict = field(default_factory=dict)      # (flag, load) -> cycles the flag may clear early
    gaps: dict = field(default_factory=dict)       # (length write, register) -> instructions between
    open: dict = field(default_factory=dict)       # (instruction, copy) -> text


def cop0(w):
    """('to'|'from', general register, control register) for mtc0 and mfc0."""
    if w >> 26 == 16 and w & 0x7ff == 0 and w >> 21 & 31 in (0, 4):
        return ('to' if w >> 21 & 31 else 'from', w >> 16 & 31, w >> 11 & 31)


def sx(v):
    return (v & 0x7fff) - (v & 0x8000)


def load_range(w, regs, store=False):
    """DMEM bytes a load reads (or a store writes), None when it is no load, 'unknown' when its address is not proven."""
    op, base = w >> 26, regs[w >> 21 & 31]
    if store:
        op = {40: 32, 41: 33, 43: 35, 58: 50}.get(op, 0)
    if op in (32, 33, 35, 36, 37, 39):
        size, off = {32: 1, 36: 1, 33: 2, 37: 2}.get(op, 4), sx(w)
    elif op == 50:
        kind = w >> 11 & 31
        size = VSIZE.get(kind, 16)
        off = ((w & 63) - (w & 64)) * size
    else:
        return None
    if not isinstance(base, int):
        return 'unknown'
    at = base + off & 0xfff
    if op == 50 and kind == 4:
        return at, 16 - at % 16
    if op == 50 and kind == 5:
        return at - at % 16, at % 16
    return at, size


def scalar(w, r):
    """(register, value) written by a scalar instruction; value None when not proven."""
    op, rs, rt, rd, imm = w >> 26, w >> 21 & 31, w >> 16 & 31, w >> 11 & 31, w & 0xffff
    a, b = r[rs], r[rt]
    known = isinstance(a, int)
    if op in (8, 9):
        return rt, a + sx(imm) & M if known else None
    if op == 12:
        if a == 'status':
            return rt, 'full' if imm & 12 == 8 else 'busy' if imm & 4 else None
        return rt, a & imm if known else a if a in ('full', 'busy') and imm & 1 else None
    if op in (13, 14):
        return rt, (a | imm if op == 13 else a ^ imm) if known else None
    if op == 15:
        return rt, imm << 16
    if op == 11 and a == 'place':
        return rt, ('below', imm)
    if op in (10, 11):
        lhs = a if op == 11 or not known else (a ^ 1 << 31) - (1 << 31)
        return rt, int(lhs < (sx(imm) if op == 10 else sx(imm) & M)) if known else None
    if op == 0:
        f, sh, both = w & 63, w >> 6 & 31, known and isinstance(b, int)
        if f in (0, 2, 3):
            if not isinstance(b, int):
                return rd, None
            return rd, (b << sh if f == 0 else b >> sh if f == 2 else ((b ^ 1 << 31) - (1 << 31)) >> sh) & M
        if f in (32, 33, 34, 35, 36, 37, 38, 39):
            if f in (33, 37, 32) and (rs == 0 or rt == 0):
                return rd, b if rs == 0 else a
            if not both:
                return rd, None
            return rd, {32: a + b, 33: a + b, 34: a - b, 35: a - b, 36: a & b, 37: a | b, 38: a ^ b, 39: ~(a | b)}[f] & M
        return rd, None
    if op in (32, 33, 35, 36, 37, 39) or op == 18 and rs in (0, 2):
        return rt, None
    return None


def check(words, base=0):
    """Walk one program. base is its first byte in IMEM."""
    rep, n = Report(), len(words)
    start = (0, (0,) + (None,) * 31, None, None, None, 0, None)
    returns = [i + 2 for i, w in enumerate(words) if w >> 26 == 3 or w >> 26 == 0 and w & 63 == 9]
    seen, count, wide = set(), Counter(), {}

    def name(i):
        return f'+0x{i * 4:03x}'

    def step(state, w, i):
        """One instruction without its control flow."""
        _, regs, sp, running, pending, after_len, land = state
        regs = list(regs)
        c0 = cop0(w)
        if land:                                   # (first byte, bytes, cycles since the wait read its flag)
            at, size, cycle, flag = land
            scalar_unit = w >> 26 != 18 or w >> 25 & 1 == 0
            cycle += scalar_unit
            if any(regs[x] == 'full' for x in (w >> 21 & 31, w >> 16 & 31)) and w >> 26 in (4, 5):
                cycle = max(cycle, 3)
            read = load_range(w, regs)
            if read == 'unknown' and flag == 'full' and cycle < EARLY:
                rep.unproven[2, i] = f'{name(i)} loads from an unproven address {cycle} cycles after a DMA_FULL wait'
            elif read and read != 'unknown':
                late = []
                for byte in range(read[0], read[0] + read[1]):
                    off = (byte - at) % 4096
                    if off < size:
                        need = cycle + (size - 1 - off) // BEAT
                        rep.early[flag, i] = min(need, rep.early.get((flag, i), need))
                    if flag == 'full' and off < size and EARLY - (size - 1 - off) // BEAT > cycle:
                        late.append(off)
                if late:
                    rep.fails[2, i] = (f'{name(i)} loads bytes {late[0]} to {late[-1]} of a {size}-byte copy to 0x{at:03x} '
                                       f'{cycle} cycles after DMA_FULL clears; they land at cycle {EARLY - (size - 1 - late[-1]) // BEAT}')
            land = (at, size, cycle, flag) if cycle < WATCH else None
        for copy in (running, pending):
            touched = copy and None not in copy[1:] and load_range(w, regs, copy[0] == WRITE)
            if touched and touched != 'unknown' and ((touched[0] - copy[1]) % 4096 < copy[2] or (copy[1] - touched[0]) % 4096 < touched[1]):
                rep.open[i, copy] = (f"{name(i)} {'writes' if copy[0] == WRITE else 'reads'} 0x{touched[0]:03x} (+{touched[1]}) inside a "
                                     f"{copy[2]}-byte copy {'from' if copy[0] == WRITE else 'to'} 0x{copy[1]:03x} no wait has finished")
        length = after_len + 1 if after_len and after_len < 40 else 0
        if c0 and c0[0] == 'to':
            value, reg = regs[c0[1]], c0[2]
            value = value if isinstance(value, int) else None
            if reg in (SPADDR, RAMADDR) and after_len:
                key = i, reg
                rep.gaps[key] = min(after_len - 1, rep.gaps.get(key, 99))
            if reg == SPADDR:
                if after_len == 1:
                    rep.fails[1, i] = f'{name(i)} writes DMA_SPADDR directly after a copy length'
                sp = value
            elif reg in (READ, WRITE):
                size = ((value & 0xff8) + 8) * ((value >> 12 & 255) + 1) if value is not None else None
                copy = (reg, sp & 0xff8 if isinstance(sp, int) else None, size)
                running, pending = (copy, pending) if running is None else (running, copy)
                length = 1
        elif c0:
            regs[c0[1]] = {STATUS: 'status', FULL: 'full', BUSY: 'busy', SPADDR: 'place'}.get(c0[2])
        else:
            wrote = scalar(w, regs)
            if wrote:
                regs[wrote[0]] = wrote[1]
        regs[0] = 0
        return (state[0], tuple(regs), sp, running, pending, length, land)

    def waited(state, flag, i):
        """The program has seen the flag clear."""
        pc, regs, sp, running, pending, length, land = state
        if flag == 'busy':
            last = pending or running
            land = (last[1], last[2], 3, 'busy') if last and last[0] == READ and None not in last[1:] else None
            return (pc, regs, sp, None, None, length, land)
        if pending is None:
            return state
        if flag[0] == 'below':
            (_, at, size), (_, to, more) = running, pending
            if None in (at, size, to, more) or not (at + size <= flag[1] and to < flag[1] < to + more):
                rep.unproven[3, i] = f'{name(i)} waits for DMA_SPADDR to reach 0x{flag[1]:03x}, which does not prove the running copy over'
                return state
            if running[0] == READ:
                land = (at, size, 3 + (flag[1] - to) // BEAT, 'place')
        elif running[0] == READ:
            if None in running[1:]:
                rep.unproven[2, i] = f'{name(i)} waits on DMA_FULL for a copy whose place or size is not proven'
            else:
                land = (running[1], running[2], 3, 'full')
        return (pc, regs, sp, pending, None, length, land)

    work = deque([start])
    while work:
        state = work.popleft()
        i = state[0]
        if not 0 <= i < n:
            continue
        if state in seen:
            continue
        here = i, state[1][31], state[3:5]         # callers and copies in flight stay apart
        count[here] += 1
        if count[here] > WIDEN:
            old = wide.get(here)
            regs = state[1] if old is None else tuple(a if a == b else None for a, b in zip(old, state[1]))
            wide[here] = regs
            state = (i, regs) + state[2:]
            if state in seen:
                continue
        seen.add(state)
        rep.reached.add(i)
        w = words[i]
        op, rs, rt = w >> 26, w >> 21 & 31, w >> 16 & 31
        regs = state[1]
        if op == 0 and w & 63 == 13:               # break
            continue
        jump = op in (2, 3) or op == 0 and w & 63 in (8, 9)
        if not (jump or op in (1, 4, 5, 6, 7)):
            out = step(state, w, i)
            work.append((i + 1,) + out[1:])
            continue
        # control flow: the delay slot runs first, then the target or the next instruction
        a, b = regs[rs], regs[rt]
        paths = []
        if jump:
            to = w & 0x3ffffff if op in (2, 3) else a // 4 if isinstance(a, int) else None
            if to is not None:
                paths = [((to * 4 - base & 0xfff) // 4, None)]
            elif w == 0x03e00008 and returns:      # a return from a caller the walk merged: try every caller
                paths = [(k, None) for k in returns]
            else:
                rep.unproven[0, i] = f'{name(i)} jumps to an unproven address'
                continue
        else:
            target = i + 1 + sx(w)
            flag = next((x for x in (a, b) if x in ('full', 'busy') or isinstance(x, tuple)), None)
            if flag and op in (4, 5):
                clear, again = (target, i + 2) if op == 4 else (i + 2, target)
                paths = [(clear, flag), (again, None)]
            else:
                test = None
                if op in (4, 5) and (rs == rt or isinstance(a, int) and isinstance(b, int)):
                    test = (rs == rt or a == b) == (op == 4)
                elif op in (1, 6, 7) and isinstance(a, int):
                    s = (a ^ 1 << 31) - (1 << 31)
                    test = {6: s <= 0, 7: s > 0}.get(op, s >= 0 if rt & 1 else s < 0)
                paths = [(p, None) for p, take in ((target, True), (i + 2, False)) if test in (None, take)]
        if i + 1 >= n:
            continue
        rep.reached.add(i + 1)
        link = (i * 4 + 8 + base) & 0xfff
        for to, flag in paths:
            s = step(state, w, i)
            if flag:
                s = waited(s, flag, i)
            regs = list(s[1])
            if op == 3 or op == 1 and rt & 16:
                regs[31] = link
            elif op == 0 and w & 63 == 9:
                regs[w >> 11 & 31] = link
            s = step((i + 1, tuple(regs)) + s[2:], words[i + 1], i + 1)
            work.append((to,) + s[1:])
    # straight-line neighbours count even where the walk did not get to
    for i, (a, b) in enumerate(zip(words, words[1:])):
        x, y = cop0(a), cop0(b)
        if x and y and x[0] == y[0] == 'to' and x[2] in (READ, WRITE) and y[2] == SPADDR:
            rep.fails[1, i + 1] = f'{name(i + 1)} writes DMA_SPADDR directly after a copy length'
    for i, w in enumerate(words):
        if cop0(w) and cop0(w)[0] == 'from' and cop0(w)[2] == FULL:
            rep.waits += 1
            if i not in rep.reached:
                rep.unproven[2, i] = f'{name(i)} reads DMA_FULL but the walk does not reach it'
    return rep


def arrays(text):
    """(name, words) of every uint32_t array in C source."""
    for name, body in re.findall(r'uint32_t\s+(\w+)\s*\[[^\]]*\]\s*=\s*\{([^}]*)\}', text):
        words = [int(x, 0) for x in re.findall(r'0x[0-9a-fA-F]+|\b\d+\b', re.sub(r'/\*.*?\*/|//[^\n]*', '', body, flags=re.S))]
        if any(c and c[0] == 'to' and c[2] in (READ, WRITE) for c in map(cop0, words)):
            yield name, words


def programs(path):
    """(name, words) of every RSP program in a linked guest: data symbols that start copies."""
    raw = Path(path).read_bytes()
    if raw[:6] != b'\x7fELF\x01\x02':
        raise ValueError(f'{path}: not a 32-bit big-endian ELF')
    shoff, = struct.unpack_from('>I', raw, 32)
    size, num = struct.unpack_from('>HH', raw, 46)
    heads = [struct.unpack_from('>10I', raw, shoff + k * size) for k in range(num)]
    symbols = {}
    for h in heads:
        if h[1] == 2:
            names = heads[h[6]][4]
            for at in range(h[4], h[4] + h[5], 16):
                n, value, length, info, _, section = struct.unpack_from('>IIIBBH', raw, at)
                if 0 < section < num and heads[section][1] == 1 and not heads[section][2] & 4 and info & 15 < 3:
                    text = raw[names + n:raw.index(b'\0', names + n)].decode()
                    if text and not text.startswith('.'):
                        old = symbols.get((section, value))
                        if old is None or length > old[1]:
                            symbols[section, value] = (text, length)
    if not symbols:
        raise ValueError(f'{path}: no symbols; use the unstripped ELF')
    places = sorted(symbols)
    for k, (section, value) in enumerate(places):
        h = heads[section]
        end = h[3] + h[5]
        if k + 1 < len(places) and places[k + 1][0] == section:
            end = min(end, places[k + 1][1])
        text, length = symbols[section, value]
        if length:
            end = min(end, value + length)
        if value % 4 or end - value < 16 or end - value > 4096 + 64:
            continue
        at = h[4] + value - h[3]
        words = struct.unpack_from(f'>{(end - value) // 4}I', raw, at)
        if any(c and c[0] == 'to' and c[2] in (READ, WRITE) for c in map(cop0, words)):
            yield text, words


def main(path, margins=False):
    bad = total = open_points = 0
    for name, words in (arrays(Path(path).read_text()) if str(path).endswith('.inc') else programs(path)):
        rep = check(words)
        total += 1
        bad += bool(rep.fails)
        print(f"{name}: {len(words) * 4} B, {'FAIL' if rep.fails else 'ok'}, {rep.waits} DMA_FULL waits, "
              f"{len(rep.reached)} of {len(words)} words walked")
        for (rule, _), text in sorted(rep.fails.items()):
            print(f"  FAIL rule {rule}{' (measured limit)' if rule == 2 else ''}: {text}")
        for text in rep.unproven.values():
            open_points += 1
            print(f'  NOT PROVEN: {text}')
        if margins:
            for flag in ('full', 'place', 'busy'):
                rows = sorted((need, i) for (f, i), need in rep.early.items() if f == flag)[:3]
                for need, i in rows:
                    print(f'  margin: +0x{i * 4:03x} is right while {'DMA_SPADDR moves on' if flag == 'place' else f'DMA_{flag.upper()} clears'} at most {need} cycles early')
            for gap, i, reg in sorted((g, i, reg) for (i, reg), g in rep.gaps.items())[:3]:
                print(f"  margin: +0x{i * 4:03x} writes {'DMA_SPADDR' if reg == SPADDR else 'DMA_RAMADDR'} {gap} instructions after a copy length")
            for text in list(rep.open.values())[:12]:
                print(f'  no wait: {text}')
    if not total:
        print('no RSP program found')
        return 2
    print(f'{total} programs, {bad} fail, {open_points} points not proven')
    return bool(bad)


if __name__ == '__main__':
    sys.exit(main(sys.argv[1], '--margins' in sys.argv))

# Author: t64-sim, Claude Opus 5.6, session 2a9e64f1
