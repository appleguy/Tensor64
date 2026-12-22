#!/usr/bin/env python3
"""mkrom.py PROGRAM.z64 IMAGEDIR OUT.z64 [INPUTS.bin]: program (< 2 MiB) + cart image + resident + inputs"""
import sys, re
p, d, o, *i = sys.argv[1:]; prog = open(p, 'rb').read(); assert len(prog) <= 0x200000
rom = bytearray(prog.ljust(0x200000, b'\0')+open(d+'/cart.bin', 'rb').read()[0x200000:])
assert len(prog) <= 0x1E0000                    # n1_map.h: blocks under the USB log buffer are read from a copy
for a, b in re.findall(r'o == (\d+)u \? (\d+)u', open(d+'/n1_map.h').read()): a, b = int(a), int(b); rom[b:b+41280] = rom[a:a+41280]; print('copied %#x to %#x' % (a, b))
for f in [d+'/resident.bin', *i]: rom += bytes(-len(rom) % 16)+open(f, 'rb').read()
rom += bytes(-len(rom) % 1024); assert len(rom) <= 0x4000000; open(o, 'wb').write(rom); print(len(rom))
