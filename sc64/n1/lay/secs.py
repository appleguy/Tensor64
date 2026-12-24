#!/usr/bin/env python3
"""secs.py TRACE_ELF_MAP TARGET_ELF_MAP OBJDUMP TRACE_OBJ TARGET_OBJ LIB...: how each linked input section of the traced (emulator) program maps to the target program.
Lines: trace address, trace size, target address, target size, alignment in the target, movable type (t code, b data, x fixed), target name.
Static names carry a number (x.45) that differs between builds, so they pair up by base name by size, then in order. Target sections without a partner get trace size 0."""
import re, subprocess, sys, collections
mt, mg, od, ot, og, *libs = sys.argv[1:]
def secs(m):
    s = open(m).read(); s = s[s.index('Linker script and memory map'):]; s = re.sub(r'\n (\S+)\n\s+0x', r'\n \1 0x', s); out = None; r = []
    for l in s.splitlines():
        x = re.match(r'\.(\w+)\s+0x', l) or re.match(r'\.(\w+)$', l)
        if x: out = x[1]
        x = re.match(r' (\S+)\s+0x([0-9a-f]+)\s+0x([0-9a-f]+) (\S.*)$', l)
        if x and out in ('text', 'bss', 'rodata', 'data', 'sdata', 'sbss', 'lit4', 'lit8') and int(x[3], 16) and int(x[2], 16) & 0x1fffffff: r.append((int(x[2], 16) & 0x1fffffff, int(x[3], 16), {'text': 't', 'bss': 'b'}.get(out, 'x'), x[4].split('/')[-1], x[1]))
    return r
al = {}
for f in (og, *libs):
    mem = f.split('/')[-1]; lib = mem if f.endswith('.a') else None
    for l in subprocess.run([od, '-h', f], capture_output=True, text=True).stdout.splitlines():
        x = re.match(r'(\S+):\s+file format', l)
        if x and lib: mem = f'{lib}({x[1]})'
        x = re.match(r'\s*\d+ (\S+)\s+([0-9a-f]+)\s.*2\*\*(\d+)', l)
        if x: al[mem, x[1]] = max(al.get((mem, x[1]), 1), 1 << int(x[3]))
main_t, main_g = ot.split('/')[-1], og.split('/')[-1]; key = lambda f, s, me: ('MAIN' if f == me else f, re.sub(r'\.\d+$', '', s))
want = collections.defaultdict(collections.deque)
for a, n, t, f, s in secs(mt): want[key(f, s, main_t)].append((a, n))
miss = 0
for a, n, t, f, s in secs(mg):
    q = want[key(f, s, main_g)]; e = next((x for x in q if x[1] == n), q[0] if q else (0, 0)); ta, tn = e; q.remove(e) if q else None; miss += not tn; k = al.get((f, s), 4 if f.startswith('crt') else 0) or (32 if t == 't' else 16)
    print('%x %x %x %x %d %s %s|%s' % (ta, tn, a, n, k, t, f, s))
ends = [max(a + n for a, n, *_ in secs(m)) for m in (mt, mg)]; print('%x 0 %x 0 16 h heap' % tuple(ends))
print('target sections without a partner:', miss, '; traced sections left over:', [(k, len(q)) for k, q in want.items() if q], file=sys.stderr)
