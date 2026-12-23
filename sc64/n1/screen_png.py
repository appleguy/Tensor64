#!/usr/bin/env python3
"""screen_png.py LOG OUTPREFIX: rebuild the framebuffer dumps of demotest (RGBA5551 rows) as PNG files"""
import sys, zlib, struct
def save(p, rows):
    w_ = len(rows[0]) // 4
    raw = b''.join(b'\0' + bytes(v for i in range(0, len(rows[0]), 4) for w in [int(r[i:i+4], 16)] for v in ((w >> 11 & 31) * 255 // 31, (w >> 6 & 31) * 255 // 31, (w >> 1 & 31) * 255 // 31)) for r in rows)
    ch = lambda t, d: struct.pack('>I', len(d)) + t + d + struct.pack('>I', zlib.crc32(t + d)); open(p, 'wb').write(b'\x89PNG\r\n\x1a\n' + ch(b'IHDR', struct.pack('>IIBBBBB', w_, 240, 8, 2, 0, 0, 0)) + ch(b'IDAT', zlib.compress(raw)) + ch(b'IEND', b''))
name, rows = 'screen', {}
for l in open(sys.argv[1], errors='replace'):
    f = l.split()
    if f[:1] == ['SCREEN']: name = f[1]
    elif f[:1] == ['F'] and len(f) == 3 and len(f[2]) in (1280, 2560):
        rows[int(f[1])] = f[2]
        if len(rows) == 240: save(f'{sys.argv[2]}-{name}.png', [rows[i] for i in range(240)]); print(name); rows = {}
