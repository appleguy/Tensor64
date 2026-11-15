"""Per-window trace-side comparison of the pos-40 and pos-127 traced tokens (b-7bk.8.20).
Run: python3 codesign/tick_e2e/b7bk820/compare_positions.py > codesign/tick_e2e/b7bk820/pos_window_compare.csv
Waits = sync-wait events (syncpoint/rspq/tile counter/w7); other = submit + cache writeback; unpriced = wall - union(events, commands)."""
import csv, sys
from pathlib import Path
D = Path(__file__).parent
rd = lambda n: {r['window']: r for r in csv.DictReader(open(D / n))}
a, b = rd('events_pos40.csv'), rd('events_pos127_new.csv')
WAIT = ('g3_prof_sp_wait', 'rspq_wait', 'tile_counter', 'w7_sp_wait'); OTHER = ('rspq_write', 'rspq_flush', 'wb', 'wbi')
f = lambda r, ks: sum(float(r[k + '_ms']) for k in ks)
w = csv.writer(sys.stdout)
w.writerow(['window', 'pos', 'wall_ms', 'cmd_ms', 'wait_ms', 'other_event_ms', 'unpriced_cpu_ms'])
for name in [k for k in a if k != 'token_ms']:
    for pos, t in ((40, a), (127, b)):
        r = t[name]
        w.writerow([name, pos, *(round(x, 3) for x in (float(r['wall_ms']), float(r['cmd_ms']), f(r, WAIT), f(r, OTHER), float(r['uncovered_ms'])))])
    w.writerow([name, 'delta127-40', *(round(float(b[name]['wall_ms']) - float(a[name]['wall_ms']), 3),
              round(float(b[name]['cmd_ms']) - float(a[name]['cmd_ms']), 3),
              round(f(b[name], WAIT) - f(a[name], WAIT), 3), round(f(b[name], OTHER) - f(a[name], OTHER), 3),
              round(float(b[name]['uncovered_ms']) - float(a[name]['uncovered_ms']), 3))])
