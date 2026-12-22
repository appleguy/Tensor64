#!/usr/bin/env python3
"""romcheck.py PROGRAM.z64 FULLROM.z64 OUT.z64 | romcheck.py cmp OUT.z64 LOG: swap in the read-back program and append a CRC32 table; or list wrong words"""
import sys, zlib, struct
TAB = 0x3FE0000
if sys.argv[1] == 'cmp':
    r = open(sys.argv[2], 'rb').read(); n = np = 0
    for l in open(sys.argv[3], errors='replace'):
        if l.startswith(('BAD', 'PASS', 'TAB')): print(l.strip())
        np += l.startswith('PASS') and 'bad=0' in l.split(); n += l.startswith('BAD')
        if l.startswith('X '):
            print(l.strip())
        if l.startswith('D '):
            f = l.split(); a = int(f[1], 16)
            for j, w in enumerate(f[2:]):
                t = struct.unpack('>I', r[a + 4 * j:a + 4 * j + 4])[0]
                if int(w, 16) != t: n += 1; print('  %08x got %s want %08x xor %08x' % (a + 4 * j, w, t, t ^ int(w, 16))) if n <= 60 else None
    print('wrong words', n, 'passes', np); sys.exit(n > 0 or np < 3)
p, f, o = (open(x, 'rb').read() if i < 2 else x for i, x in enumerate(sys.argv[1:4])); assert len(p) <= 0x1E0000 and len(f) <= TAB
r = bytearray(p.ljust(0x1E0000, b'\0') + f[0x1E0000:]); r += bytes(TAB - len(r))   # 0x1E0000 up: mkrom.py's expert copies, read by romcheck.c
r += b''.join(struct.pack('>I', zlib.crc32(r[i:i + 4096])) for i in range(0, TAB, 4096)); r += bytes(0x4000000 - len(r)); open(o, 'wb').write(r)
