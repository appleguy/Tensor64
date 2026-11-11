#!/usr/bin/env python3
"""Convert SC64 raw USB screenshot data (RGBA5551 big-endian) to PNG."""
import sys, os, struct, zlib
from pathlib import Path

def write_png(filename, width, height, rgba_data):
    raw_rows = b''.join(b'\x00' + rgba_data[y*width*4 : (y+1)*width*4] for y in range(height))
    compressed = zlib.compress(raw_rows, 9)
    def chunk(ctype, data):
        return struct.pack('>I', len(data)) + ctype + data + struct.pack('>I', zlib.crc32(ctype + data) & 0xffffffff)
    ihdr = struct.pack('>IIBBBBB', width, height, 8, 6, 0, 0, 0)
    png = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', ihdr) + chunk(b'IDAT', compressed) + chunk(b'IEND', b'')
    with open(filename, 'wb') as fp:
        fp.write(png)

def raw_5551_to_rgba(raw_bytes, width, height):
    rgba = bytearray(width * height * 4)
    offset = 0
    if len(raw_bytes) >= width * height * 2 + 16:
        hdr = struct.unpack(">IIII", raw_bytes[:16])
        if hdr[0] == 2: # DATATYPE_SCREENSHOT
            offset = 16
            width = hdr[2]
            height = hdr[3]
            rgba = bytearray(width * height * 4)
    
    for i in range(width * height):
        if offset + i * 2 + 1 >= len(raw_bytes):
            break
        val = (raw_bytes[offset + i*2] << 8) | raw_bytes[offset + i*2 + 1]
        r = ((val >> 11) & 0x1f) * 255 // 31
        g = ((val >> 6) & 0x1f) * 255 // 31
        b = ((val >> 1) & 0x1f) * 255 // 31
        a = 255 if (val & 1) else 0
        idx = i * 4
        rgba[idx] = r
        rgba[idx+1] = g
        rgba[idx+2] = b
        rgba[idx+3] = a
    return width, height, bytes(rgba)

def main():
    if len(sys.argv) < 3:
        print("Usage: t64_screen_grab.py <input.raw> <output.png> [width] [height]")
        sys.exit(1)
    inp = Path(sys.argv[1])
    out = Path(sys.argv[2])
    w = int(sys.argv[3]) if len(sys.argv) > 3 else 320
    h = int(sys.argv[4]) if len(sys.argv) > 4 else 240
    data = inp.read_bytes()
    w, h, rgba = raw_5551_to_rgba(data, w, h)
    write_png(out, w, h, rgba)
    print(f"Saved screenshot PNG: {out} ({w}x{h})")

if __name__ == "__main__":
    main()
