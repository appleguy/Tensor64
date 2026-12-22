#!/usr/bin/env python3
"""mkrom.py PROGRAM.z64 IMAGEDIR OUT.z64 [INPUTS.bin]: program (< 2 MiB) + cart image + resident + inputs"""
import sys, re, json, hashlib, os, subprocess, tempfile
p, d, o, *i = sys.argv[1:]; prog = open(p, 'rb').read(); assert len(prog) <= 0x200000
m = json.load(open(d+'/manifest.json'))['files']; hd = open(d+'/n1_map.h').read()
for f in ('cart.bin', 'resident.bin'): assert hashlib.sha256(open(d+'/'+f, 'rb').read()).hexdigest() == m[f]['sha256'], f+' differs from the manifest'
with tempfile.TemporaryDirectory() as t: subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'gen_map.py'), d, t+'/m'], check=True); assert open(t+'/m').read() == hd, 'n1_map.h does not fit this image: run gen_map.py'
e = os.path.join(os.path.dirname(os.path.abspath(p)), 'obj', os.path.basename(p)[:-4]+'.elf'); elf = open(e, 'rb').read()   # the program inside the ROM is compressed: look in the ELF it was made from
assert os.path.getmtime(e) <= os.path.getmtime(p), 'the ROM is older than its ELF: run make'
if os.path.basename(p) != 'layer.z64': assert re.search(r'N1_IMAGE "(.*?)"', hd)[1].encode() in elf, 'program was built with another map'
rom = bytearray(prog.ljust(0x200000, b'\0')+open(d+'/cart.bin', 'rb').read()[0x200000:])
assert len(prog) <= 0x1E0000                    # n1_map.h: blocks under the USB log buffer are read from a copy
for a, b in re.findall(r'o == (\d+)u \? (\d+)u', open(d+'/n1_map.h').read()): a, b = int(a), int(b); rom[b:b+41280] = rom[a:a+41280]; print('copied %#x to %#x' % (a, b))
for f in [d+'/resident.bin', *i]: rom += bytes(-len(rom) % 16)+open(f, 'rb').read()
rom += bytes(-len(rom) % 1024); assert len(rom) <= 0x4000000; open(o, 'wb').write(rom); print(len(rom))
