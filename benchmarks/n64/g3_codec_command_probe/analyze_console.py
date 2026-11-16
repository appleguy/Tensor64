"""b-2lec console ABBA: CRC equality + per-format slope/intercept of SAMPLE ticks vs groups.
usage: analyze_console.py LOG... (name console_f{fmt}.log); prints per-log CRC and fits."""
import re, sys, statistics as st, collections
from pathlib import Path

def fit(xs, ys):
    n = len(xs); mx = sum(xs)/n; my = sum(ys)/n
    sxx = sum((x-mx)**2 for x in xs)
    b = sum((x-mx)*(y-my) for x, y in zip(xs, ys))/sxx
    return b, my-b*mx

def load(path):
    rec = collections.defaultdict(list); ring = []
    for l in Path(path).read_text(errors='replace').splitlines():
        p = l.split(',')
        if l.startswith('T64IRQ,SAMPLE,'):
            e = dict(x.split('=', 1) for x in p[2:])
            rec[(int(e['fixture']), int(e['mode']), int(e['tiles']))].append((int(e['groups']), int(e['ticks'])))
        elif l.startswith('T64IRQ,RING,'):
            ring.append(dict(x.split('=', 1) for x in p[2:]))
    return rec, ring

if __name__ == '__main__':
    for path in sys.argv[1:]:
        rec, ring = load(path)
        fmt = int(re.search(r'console_f(\d)', path).group(1))
        _, aring = load(f'/Volumes/NVM/Tensor64-Private/working/b2lec-prod-route/ares{fmt}.log')
        same = [(r['output_crc'], r['output_crc_visit1']) for r in ring] == [(r['output_crc'], r['output_crc_visit1']) for r in aring]
        print(path, 'rings', len(ring), 'ok', all(r['ok'] == '1' for r in ring), 'ring CRCs == Ares', same)
        for (fx, mode, tiles), pts in sorted(rec.items()):
            if tiles != 16: continue
            # median per group count; slope per group and per tile-group (/tiles)
            by = collections.defaultdict(list)
            for g, t in pts: by[g].append(t)
            xs = sorted(by); ys = [st.median(by[g]) for g in xs]
            b, a = fit(xs, ys)
            print(f'  fx={fx} mode={mode} tiles={tiles} groups={xs} med={ys} slope/group={b:.0f} per-tile-group={b/tiles:.1f} icpt={a:.0f}')
