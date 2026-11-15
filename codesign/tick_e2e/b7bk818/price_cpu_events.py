#!/usr/bin/env python3
"""Price token-127 CPU events from the b-nt89 CPU-stamp trace ROM captures.
usage: price_cpu_events.py <out.csv> <guest_usb.log> [<guest_usb.log> ...]   (one per trace run)
Per-run rows plus an 'avg' row set: count/total are per-run means, mean/p50 pool all intervals.
Check: token span vs union of event intervals and RSP command windows (uncovered_ms)."""
import csv, re, statistics, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'benchmarks/n64/g3_champ16k_runtime_v1'))
from rsp_clock_trace import parse_cpu_events

HZ = 46875000
ms = lambda t: t * 1000.0 / HZ
SITES = {('syncpoint_wait', 0): 'g3_prof_sp_wait', ('syncpoint_wait', 1): 'rspq_wait', ('syncpoint_wait', 2): 'tile_counter',
         ('syncpoint_wait', 3): 'w7_sp_wait', ('rsp_submit', 0): 'rspq_write', ('rsp_submit', 1): 'rspq_flush',
         ('cache_writeback', 0): 'wb', ('cache_writeback', 1): 'wbi'}


def union_ticks(spans):
    total, end = 0, None
    for a, b in sorted(spans):
        if end is None or a > end: total += b - a; end = b
        elif b > end: total += b - end; end = b
    return total


def load(path):
    text = Path(path).read_text(errors='replace')
    r = parse_cpu_events(text, HZ)
    cmds = [tuple(map(int, m)) for m in re.findall(r'T64RSPTRACE,COMMAND,index=\d+,start=(\d+),end=(\d+),groups=\d+', text)]
    o = r['origin_tick']
    r['commands'] = [((a - o) & 0xffffffff, (b - o) & 0xffffffff) for a, b in cmds]
    return r


def rows_for(run, r):
    out = []
    by = {}
    for iv in r['intervals']:
        by.setdefault((iv['event'], None), []).append(iv['ticks'])
        by.setdefault((iv['event'], SITES[(iv['event'], iv['arg'])]), []).append(iv['ticks'])
    for (ev, site), v in sorted(by.items(), key=lambda x: (x[0][0], x[0][1] or '')):
        out.append([run, ev, site or 'all', len(v), ms(sum(v)), ms(statistics.mean(v)), ms(statistics.median(v))])
    return out, by


def main():
    out, logs = sys.argv[1], sys.argv[2:]
    runs = [load(p) for p in logs]
    rows, pooled = [], {}
    for i, r in enumerate(runs):
        rr, by = rows_for('r%d' % (i + 1), r)
        rows += rr
        for k, v in by.items(): pooled.setdefault(k, []).append(v)
        cmd = r['commands']
        cmd_sum = sum(b - a for a, b in cmd)
        cmd_span = cmd[-1][1] - cmd[0][0]
        spans = [(iv['start_ticks'], iv['start_ticks'] + iv['ticks']) for iv in r['intervals']]
        cover = union_ticks(spans + cmd)
        ev_sum = sum(iv['ticks'] for iv in r['intervals'])
        rows += [['r%d' % (i + 1), 'token_span', 'start_to_end', 1, r['token_ms'], r['token_ms'], r['token_ms']],
                 ['r%d' % (i + 1), 'rsp_command_span', 'first_start_to_last_end', len(cmd), ms(cmd_span), ms(cmd_span / len(cmd)), ms(statistics.median(b - a for a, b in cmd))],
                 ['r%d' % (i + 1), 'rsp_command_windows_sum', 'sum', len(cmd), ms(cmd_sum), ms(cmd_sum / len(cmd)), ms(statistics.median(b - a for a, b in cmd))],
                 ['r%d' % (i + 1), 'check_uncovered', 'token_minus_union(events,commands)', 1, ms(r['token_ticks'] - cover), '', ''],
                 ['r%d' % (i + 1), 'check_residual_naive', 'token_minus_sum(events)_minus_sum(commands)', 1, ms(r['token_ticks'] - ev_sum - cmd_sum), '', '']]
    n = len(runs)
    for ev in ('rsp_submit', 'syncpoint_wait', 'cache_writeback', 'checked_add'):  # an event never hit still gets a zero row
        if (ev, None) not in pooled:
            rows.append(['avg', ev, 'all', 0, 0.0, '', ''])
    for (ev, site), vs in sorted(pooled.items(), key=lambda x: (x[0][0], x[0][1] or '')):
        allv = [t for v in vs for t in v]
        rows.append(['avg', ev, site or 'all', sum(len(v) for v in vs) / n, ms(sum(allv)) / n, ms(statistics.mean(allv)), ms(statistics.median(allv))])
    rows.append(['avg', 'token_span', 'start_to_end', 1, statistics.mean(r['token_ms'] for r in runs), '', ''])
    with open(out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['run', 'event', 'site', 'count', 'total_ms', 'mean_ms', 'p50_ms'])
        w.writerows(rows)
    for row in rows:
        if row[0] == 'avg' or row[1].startswith('check'): print(row)


if __name__ == '__main__':
    main()
