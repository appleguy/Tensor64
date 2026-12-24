#!/usr/bin/env python3
"""compare.py BASE_DIR NEW_DIR [REFERENCE]: every token's id and checksum, time, and cache counts per token (emulator logs guest.log, snap.txt)"""
import re, sys
def toks(d):
    g = {}
    for l in open(d + '/guest.log', errors='replace'):
        f = l.split()
        if len(f) == 6 and f[0] == 'T': g[f[1], int(f[2])] = (f[3], f[4], float(f[5]))
    return g
def snaps(d):
    o, r = None, []
    for l in open(d + '/snap.txt'):
        v = {k: int(x) for k, x in re.findall(r'(\w+)=(\d+)', l)}
        if ' open ' in l: o = v
        elif o and v['win'] == o['win']: r.append((v['win'], *[v[k] - o[k] for k in ('imiss', 'dmiss', 'dwb', 'cyc')]))
    return r
a, b = toks(sys.argv[1]), toks(sys.argv[2]); same = [k for k in a if k in b and a[k][:2] == b[k][:2]]
print(f'{len(a)} base tokens, {len(b)} new, {len(same)} identical (token and checksum)')
if len(sys.argv) > 3:
    e = {(f[1], int(f[2])): tuple(f[3:5]) for f in map(str.split, open(sys.argv[3])) if f and f[0] == 'T'}
    for n, g in ('base', a), ('new', b): print(f'reference: {n} {sum(g.get(k, (0, 0))[:2] == e[k] for k in e)} of {len(e)}')
k = [x for x in a if x in b]; m = lambda g: sum(g[x][2] for x in k) / len(k)
print(f'mean ms {m(a):.1f} -> {m(b):.1f} ({m(b) - m(a):+.1f}), worst {max(a[x][2] for x in k):.1f} -> {max(b[x][2] for x in k):.1f}, slower tokens {sum(b[x][2] > a[x][2] for x in k)}')
sa, sb = snaps(sys.argv[1]), snaps(sys.argv[2]); n = min(len(sa), len(sb))
for i, t in enumerate(('code misses', 'data misses', 'write-backs'), 1): print(f'{t} per token {sum(x[i] for x in sa[:n]) / n:,.0f} -> {sum(x[i] for x in sb[:n]) / n:,.0f}')
print(f'whole window, ms {sum(x[4] for x in sa[:n]) / n / 93750:.1f} -> {sum(x[4] for x in sb[:n]) / n / 93750:.1f}')
