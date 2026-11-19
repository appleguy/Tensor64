#!/usr/bin/env python3
"""Render what the TV scans out from ares_frame_grab.py output (frame_N.png + frame_N.json).

The grabber dumps 240 raw framebuffer rows from VI_ORIGIN regardless of the VI window,
so rows past the band show unrelated RDRAM. This maps each of the 237 visible NTSC lines
(half-lines 37..511) through V_VIDEO and Y_SCALE; lines outside the window are black.
Writes scanout_N.png (320x240) and scanout_N_x2.png (nearest-neighbour 2x)."""
import json, struct, sys, zlib
from pathlib import Path

def read_png(path):
    d = Path(path).read_bytes(); pos = 8; idat = b''
    while pos < len(d):
        n, t = struct.unpack('>I4s', d[pos:pos + 8])
        body = d[pos + 8:pos + 8 + n]
        if t == b'IHDR': w, h = struct.unpack('>II', body[:8])
        elif t == b'IDAT': idat += body
        pos += 12 + n
    raw = zlib.decompress(idat); stride = w * 4 + 1
    return w, h, [raw[y * stride + 1:(y + 1) * stride] for y in range(h)]

def write_png(path, w, h, rows):
    raw = b''.join(b'\0' + r for r in rows)
    def chunk(t, b): return struct.pack('>I', len(b)) + t + b + struct.pack('>I', zlib.crc32(t + b) & 0xffffffff)
    Path(path).write_bytes(b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 6, 0, 0, 0))
                           + chunk(b'IDAT', zlib.compress(raw, 6)) + chunk(b'IEND', b''))

def scanout(png, meta):
    w, h, rows = read_png(png); vi = json.load(open(meta))['vi']
    ys = vi['y_scale'] & 0xfff
    first_half = 37                       # libdragon NTSC progressive preset: V_START 0x25
    black = bytes([0, 0, 0, 255]) * w
    out = []
    for line in range(240):
        half = first_half + 2 * line
        if half < vi['v_start'] or half >= vi['v_end']:
            out.append(black); continue
        src = ((half - vi['v_start']) // 2) * ys // 1024
        out.append(rows[src] if src < h else black)
    return w, out

for png in sys.argv[1:]:
    p = Path(png); w, out = scanout(p, p.with_suffix('.json'))
    n = p.stem.replace('frame_', '')
    write_png(p.parent / f'scanout_{n}.png', w, 240, out)
    big = []
    for r in out:
        row = b''.join(r[i:i + 4] * 2 for i in range(0, len(r), 4)); big += [row, row]
    write_png(p.parent / f'scanout_{n}_x2.png', w * 2, 480, big)
    print('wrote', p.parent / f'scanout_{n}.png')
