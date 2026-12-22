#!/usr/bin/env python3
"""mkrom.py PROGRAM.z64 IMAGEDIR OUT.z64 [INPUTS.bin]: program (< 2 MiB) + cart image + resident + inputs"""
import sys, re, json, hashlib
p, d, o, *i = sys.argv[1:]; prog = open(p, 'rb').read(); assert len(prog) <= 0x200000
m = json.load(open(d+'/manifest.json'))['files']; hd = open(d+'/n1_map.h').read()
for f in ('cart.bin', 'resident.bin'): assert hashlib.sha256(open(d+'/'+f, 'rb').read()).hexdigest() == m[f]['sha256'], f+' differs from the manifest'
assert m['cart.bin']['sha256'] in hd, 'n1_map.h is from another image'
if b't64n1/engram-' in prog: assert re.search(r'N1_TABLE "(.*?)"', hd)[1].encode() in prog, 'program was built for another image'
rom = bytearray(prog.ljust(0x200000, b'\0')+open(d+'/cart.bin', 'rb').read()[0x200000:])
assert len(prog) <= 0x1E0000                    # n1_map.h: blocks under the USB log buffer are read from a copy
for a, b in re.findall(r'o == (\d+)u \? (\d+)u', open(d+'/n1_map.h').read()): a, b = int(a), int(b); rom[b:b+41280] = rom[a:a+41280]; print('copied %#x to %#x' % (a, b))
for f in [d+'/resident.bin', *i]: rom += bytes(-len(rom) % 16)+open(f, 'rb').read()
rom += bytes(-len(rom) % 1024); assert len(rom) <= 0x4000000; open(o, 'wb').write(rom); print(len(rom))
