#!/usr/bin/env python3
"""Price token-127 per-op CPU stamps (kind 10/11) from trace-ROM guest logs; plain-ROM span from its token-127 total_ticks.
usage: price_cpu_ops.py <out.csv> --trace log [log ...] --plain log [log ...]
Plain span = G3_SUSTAINED_TOKEN index=0 total_ticks (t0..after sampler) of the plain ROM; the traced ROM reports the same
field, so overhead = traced total_ticks - plain total_ticks (like for like). The stamp span (start of pos127 to start of
pos128) also covers loop bookkeeping and is reported separately."""
import argparse, csv, re, statistics, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'benchmarks/n64/g3_champ16k_runtime_v1'))
from rsp_clock_trace import parse_cpu_events
sys.path.insert(0, str(Path(__file__).resolve().parent))

HZ = 46875000
ms = lambda t: t * 1000.0 / HZ
GROUP = {'head_route_handoff': 'head', 'head_input_decode': 'head', 'router': 'mid', 'route_publish': 'mid',
         'token_end': 'mid', 'post_final_norm': 'post', 'post_logits_head': 'post', 'post_logits_argmax': 'post',
         'sampler_select': 'post', 'sampler_observe': 'post', 'engram': 'mid',
         'post_logits_crc': 'post', 'post_status_update': 'post', 'post_guard_check': 'post', 'post_heap_sample_aux': 'post',
         'head_sd_token_start': 'head', 'head_pi_fast_set': 'head', 'post_pi_fast_clear': 'post'}


# ops that run after t0..elapsed closes (inside the stamp span, outside the reported total_ticks)
OUTSIDE = {'post_logits_crc', 'post_status_update', 'post_guard_check', 'post_heap_sample_aux'}


def union(spans):
    total, end = 0, None
    for a, b in sorted(spans):
        if end is None or a > end: total += b - a; end = b
        elif b > end: total += b - end; end = b
    return total


def token0(text):
    m = re.search(r'T64BENCH,G3_SUSTAINED_TOKEN,index=0,.*?total_ticks=(\d+)', text)
    if not m: raise ValueError('token index 0 total_ticks missing')
    return int(m.group(1))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--trace', nargs='+', required=True)
    ap.add_argument('--plain', nargs='+', required=True); a = ap.parse_args()
    runs, rows, pooled = [], [], {}
    for i, path in enumerate(a.trace):
        text = Path(path).read_text(errors='replace'); r = parse_cpu_events(text, HZ); r['t0'] = token0(text)
        o = r['origin_tick']
        cmds = [((int(x) - o) & 0xffffffff, (int(y) - o) & 0xffffffff)
                for x, y in re.findall(r'T64RSPTRACE,COMMAND,index=\d+,start=(\d+),end=(\d+),groups=\d+', text)]
        r['cmds'] = cmds; runs.append(r)
        by = {}
        for op in r['ops']: by.setdefault(op['op'], []).append(op['ticks'])
        for k, v in by.items(): pooled.setdefault(k, []).append(v)
        for k, v in sorted(by.items()):
            rows.append(['r%d' % (i + 1), k, GROUP[k], len(v), ms(sum(v)), ms(statistics.mean(v)), ms(statistics.median(v))])
        ev = [(x['start_ticks'], x['start_ticks'] + x['ticks']) for x in r['intervals']]
        opsp = [(x['start_ticks'], x['start_ticks'] + x['ticks']) for x in r['ops'] if x['op'] != 'engram']
        tk = r['token_ticks']
        r['unc_ev_cmd'] = tk - union(ev + cmds)
        r['unc_all'] = tk - union(ev + cmds + opsp + [(x['start_ticks'], x['start_ticks'] + x['ticks']) for x in r['ops'] if x['op'] == 'engram'])
        r['op_sum'] = {g: sum(x['ticks'] for x in r['ops'] if GROUP[x['op']] == g) for g in ('head', 'mid', 'post')}
    n = len(runs)
    for k, vs in sorted(pooled.items()):
        allv = [t for v in vs for t in v]
        rows.append(['avg', k, GROUP[k], sum(len(v) for v in vs) / n, ms(sum(allv)) / n, ms(statistics.mean(allv)), ms(statistics.median(allv))])
    mean = lambda f: statistics.mean(f(r) for r in runs)
    for g in ('head', 'mid', 'post'):
        rows.append(['avg', g + '_total', 'sum', '', ms(mean(lambda r: r['op_sum'][g])), '', ''])
    plain = [token0(Path(p).read_text(errors='replace')) for p in a.plain]
    tr = [r['t0'] for r in runs]
    rows += [['avg', 'plain_token127_span', 'total_ticks_idx0', len(plain), ms(statistics.mean(plain)), '', ''],
             ['avg', 'traced_token127_span', 'total_ticks_idx0', n, ms(statistics.mean(tr)), '', ''],
             ['avg', 'trace_overhead_estimate', 'traced_minus_plain', '', ms(statistics.mean(tr) - statistics.mean(plain)), '', ''],
             ['avg', 'outside_elapsed_bookkeeping', 'crc+status+guard+heap_aux', n,
              ms(mean(lambda r: sum(x['ticks'] for x in r['ops'] if x['op'] in OUTSIDE))), '', ''],
             ['avg', 'traced_stamp_span', 'start_to_end', n, mean(lambda r: r['token_ms']), '', ''],
             ['avg', 'check_uncovered_events_rsp', 'token_minus_union(events,commands)', n, ms(mean(lambda r: r['unc_ev_cmd'])), '', ''],
             ['avg', 'check_uncovered_with_ops', 'token_minus_union(events,commands,ops)', n, ms(mean(lambda r: r['unc_all'])), '', '']]
    with open(a.out, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['run', 'op', 'group', 'count', 'total_ms', 'mean_ms', 'p50_ms']); w.writerows(rows)
    for row in rows:
        if row[0] == 'avg': print(row)


if __name__ == '__main__':
    main()
