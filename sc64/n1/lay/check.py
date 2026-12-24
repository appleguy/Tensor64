#!/usr/bin/env python3
"""check.py UNITS_AFTER ORDER...: did the linker put every listed section where the order file says?"""
import sys
at = {}
for l in open(sys.argv[1]): a, n, t, s = l.split(None, 3); at.setdefault(s.strip(), []).append(int(a, 16) & 0x1fffffff)
bad = n = 0
for f in sys.argv[2:]:
    for l in open(f):
        a, z, s, *_ = l.split(); n += 1
        if s.startswith('crt|'): continue
        if int(a, 16) not in at.get(s, []): bad += 1; print('moved', s, a, [hex(x) for x in at.get(s, [])]) if bad < 6 else None
print(n, 'sections,', bad, 'not where the order file says')
sys.exit(bad > 0)
