#!/usr/bin/env python3
"""mkrom.py PROGRAM.z64 IMAGEDIR OUT.z64 [INPUTS.bin] [--state STATE.bin [--card-states]] [--tok TABLEDIR]: program (< 2 MiB) + cart image + resident + inputs + stored prompt states (host_state.c)"""
import struct, sys, re, json, hashlib, os, subprocess, tempfile
a = sys.argv[1:]; card = '--card-states' in a; st = a.pop(a.index('--state') + 1) if '--state' in a else None; tk = a.pop(a.index('--tok') + 1) if '--tok' in a else None; p, d, o, *i = [x for x in a if x not in ('--state', '--tok', '--card-states')]; prog = open(p, 'rb').read(); assert len(prog) <= 0x200000
m = json.load(open(d+'/manifest.json'))['files']; hd = open(d+'/n1_map.h').read()
for f in ('cart.bin', 'resident.bin'): assert hashlib.sha256(open(d+'/'+f, 'rb').read()).hexdigest() == m[f]['sha256'], f+' differs from the manifest'
TOP = 0x3FD8000   # SL_AT in n1_rsp.h: card sectors are written from here up to the save area at 0x3FE0000, so nothing of the ROM may lie there
with tempfile.TemporaryDirectory() as t: subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'gen_map.py'), d, t+'/m'], check=True); assert open(t+'/m').read() == hd, 'n1_map.h does not fit this image: run gen_map.py'
e = os.path.join(os.path.dirname(os.path.abspath(p)), 'obj', os.path.basename(p)[:-4]+'.elf'); elf = open(e, 'rb').read()   # the program inside the ROM is compressed: look in the ELF it was made from
assert os.path.getmtime(e) <= os.path.getmtime(p), 'the ROM is older than its ELF: run make'
if os.path.basename(p) != 'layer.z64': assert re.search(r'N1_IMAGE "(.*?)"', hd)[1].encode() in elf, 'program was built with another map'
rom = bytearray(prog.ljust(0x200000, b'\0')+open(d+'/cart.bin', 'rb').read()[0x200000:])
assert len(prog) <= 0x1E0000                    # n1_map.h: blocks under the USB log buffer are read from a copy
if tk:                                          # demo.c's N1_TOK_OFF, in the free ROM below that buffer
    assert len(prog) <= 0x180000
    for name, at, room in (('n1_bpe.bin', 0x180000, 0x2000), ('n1_wp.bin', 0x182000, 0x40000)):   # gen_tok.py; the second is only for the fact search
        if os.path.exists(f := os.path.join(tk, name)): t = open(f, 'rb').read(); assert len(t) <= room; rom[at:at+len(t)] = t
for a, b in re.findall(r'o == (\d+)u \? (\d+)u', open(d+'/n1_map.h').read()): a, b = int(a), int(b); rom[b:b+41280] = rom[a:a+41280]; print('copied %#x to %#x' % (a, b))
# dense 4-bit matrices: from two columns per byte to two rows per byte, the layout the experts already have. Tile, 1032 bytes: [2 halves][64 columns][8 rows], row r in the low and row r + 8 in the high four bits; then 4 scales
def rows(b):
    m = int.from_bytes(b'\x0f' * 256, 'big'); out = bytearray()
    for t in range(0, len(b), 1032):
        q = [int.from_bytes(b[t+i:t+i+256], 'big') for i in range(0, 1024, 256)]
        for h in 0, 2:
            l = (q[h] & m | (q[h+1] & m) << 4).to_bytes(256, 'big'); r = (q[h] >> 4 & m | q[h+1] & m << 4).to_bytes(256, 'big')
            for i in range(0, 256, 8): out += l[i:i+8] + r[i:i+8]
        out += b[t+1024:t+1032]
    return out
man = json.load(open(d+'/manifest.json'))
for k, (a, n, *_) in man['cart'].items():
    if not re.search(r'expert|head|route', k): assert n % 1032 == 0, k; rom[a:a+n] = rows(rom[a:a+n])
res = bytearray(open(d+'/resident.bin', 'rb').read())
for v in man['resident'].values():
    if v['fmt'] == 'dense-w4': res[v['off']:v['off']+v['bytes']] = rows(res[v['off']:v['off']+v['bytes']])
# the head: eight rows interleaved per group and scales as 32-bit floats, as n1.h's w8_prep does for the routing layers
c = json.load(open(d+'/manifest.json'))['cart']; heads = [v for k, v in c.items() if re.fullmatch(r'head\.\d+', k)]; assert len(heads) == 16
for a, n, *_ in heads:
    w = bytes(rom[a:a+65536]); q = bytearray(65536)
    for r in range(128): q[4096*(r >> 3) + 2*(r & 3) + (r >> 2 & 1):4096*((r >> 3) + 1):8] = w[512*r:512*(r+1)]
    rom[a:a+66048] = q + struct.pack('>128f', *struct.unpack('>128e', rom[a+65536:a+65792])); assert n == 66048
rom += bytes(-len(rom) % 16)+res; rom += bytes(-len(rom) % 16); at = len(rom) + (0x100000 if b'N1EMUGAP' in elf else 0x40000)        # N1_ST_OFF in n1_state.h
for f in i: rom += open(f, 'rb').read(); rom += bytes(-len(rom) % 16)
if st and ((at + len(s := open(st, 'rb').read()) + 1023) // 1024 * 1024 > TOP or card and b'N1EMUGAP' not in elf):    # they do not fit, or their room is wanted: the program reads them from the card (the emulator has none)
    print(f'stored states left out of the ROM: copy {st} to the card as t64n1/states-{s[16:80].rstrip(bytes(1)).decode()}.bin'); st = None; open(o + '.needs-states', 'w').close()
elif os.path.exists(o + '.needs-states'): os.remove(o + '.needs-states')
if st: assert len(rom) <= at, 'inputs reach into the stored states'; rom += bytes(at - len(rom)) + open(st, 'rb').read()
elif len(rom) <= at: rom += bytes(at + 8 - len(rom))   # no stored states: wipe the magic of any an earlier ROM left in cart memory
rom += bytes(-len(rom) % 1024); assert len(rom) <= TOP, 'reaches the card read slots'; open(o, 'wb').write(rom); print(len(rom))
