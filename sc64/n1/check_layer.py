#!/usr/bin/env python3
"""check_layer.py make IMAGEDIR SITES OUT.bin   pack host layer inputs (big-endian) for the C layer
   check_layer.py cmp IMAGEDIR LOG             compare 'site pos op crc' lines with the n1ref trace"""
import json, re, struct, sys
import numpy as np
d = sys.argv[2]
if sys.argv[1] == 'make':
    z = np.load(d+'/layer-inputs.npz'); S = [int(s) for s in sys.argv[3].split(',')]; n = len(z['ids'])
    with open(sys.argv[4], 'wb') as f:
        f.write(struct.pack('>2I', len(S), n))
        for s in S:
            for p in range(n): f.write(struct.pack('>I', s)+z[f'x.{s}.{p}'].astype('>f4').tobytes())
    print(f'{len(S)} sites x {n} positions')
else:
    want = {}
    for t in json.load(open(d+'/trace.json'))[0]['traces']:
        for name, crc, *_ in t['ops']:
            k, _, op = name.partition('.'); want[99, t['pos'], name] = crc
            for pre, off, tag in (('site', 2, ''), ('route', 0, 'route.'), ('pair', 0, ''), ('core', 0, '')):
                if k.startswith(pre) and k[len(pre):].isdigit(): want[int(k[len(pre):])-off, t['pos'], 'pair' if pre == 'pair' and op == 'out' else tag+op] = crc
    ok = bad = 0; first = None; seen = set()
    for l in open(sys.argv[3], errors='replace'):
        w = l.split()
        if w[:1] == ['V']: rows = [(w[1], w[2], *t.split('=')) for t in w[3:]]
        else: rows = [w]
        for w in rows:
          if len(w) != 4 or not (w[0].lstrip('-').isdigit() and w[1].isdigit()): continue
          k = (int(w[0]), int(w[1]), w[2]); g = want.get(k) == w[3]; ok += g; bad += not g; seen.add(k[:2])
          if not g and first is None: first = (k, w[3], want.get(k))
    log = open(sys.argv[3], errors='replace').read(); m = re.search(r'IN,sites=(\d+),pos=(\d+)', log); want_n = int(m[1]) * int(m[2]) if m else '?'
    print(f'{ok} checksums match, {bad} differ, {len(seen)} of {want_n} layer visits; first difference {first}'); sys.exit(bad > 0 or len(seen) != want_n or 'S,err=none' not in log)   # IN starts a run and gives its size, S ends it
