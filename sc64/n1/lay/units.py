"""units.py MAP: linker input sections of .text and .bss as 'addr size t|b file|section' lines."""
import re, sys
s = open(sys.argv[1]).read(); s = s[s.index('Linker script and memory map'):]; out = None
s = re.sub(r'\n (\S+)\n\s+0x', r'\n \1 0x', s)
for l in s.splitlines():
    m = re.match(r'\.(\w+)\s+0x', l) or re.match(r'\.(\w+)$', l)
    if m: out = m[1]
    m = re.match(r' (\S+)\s+0x([0-9a-f]+)\s+0x([0-9a-f]+) (\S.*)$', l)
    if m and out in ('text', 'bss') and int(m[3], 16) and int(m[2], 16) & 0x1fffffff: print('%x %x %s %s|%s' % (int(m[2], 16), int(m[3], 16), out[0], m[4].split('/')[-1], m[1]))
