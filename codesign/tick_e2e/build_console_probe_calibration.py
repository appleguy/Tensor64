"""Build console_probe_calibration.json from the b-7bk.8.3.5/.6 console captures.

CPU groups: T64CPUG samples (3 guests x 9 reps x 2 data patterns pooled per shape).
SP DMA geometry2: T64OCC samples, PI-idle mode, per-event busy/issue-to-idle ticks pooled over guests.
Ticks are CP0 Count ticks at 46.875 MHz.
"""
from __future__ import annotations

import collections
import json
import statistics
from pathlib import Path

HERE = Path(__file__).parent
PRIVATE = Path('/Volumes/NVM/Tensor64-Private/working')
CPU_DIR = PRIVATE / 'g3_cpu_group_probe/t64-probe-console-price-tick-cpu-groups'
SP_DIR = PRIVATE / 'g3_sp_dma_occupancy_probe/t64-probe-console-price-tick-sp-geometry2'
TICKS_PER_MS = 46875.0
EVENTS_CSV = Path('/Volumes/NVM/Tensor64-Private/results/b-7bk818-cpu-event-prices/token127_events.csv')
OPS_DIR820 = Path('/Volumes/NVM/Tensor64-Private/results/b-7bk820-tick-probe')
OPS_CSV = Path('/Volumes/NVM/Tensor64-Private/results/b-7bk8181-cpu-op-prices/token127_ops.csv')
OUT = HERE / 'console_probe_calibration.json'


def _kv(line):
    return dict(x.split('=', 1) for x in line.strip().split(',')[2:])


def _pct(values, q):
    v = sorted(values)
    i = (len(v) - 1) * q
    lo = int(i)
    hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (i - lo)


def _stats(values):
    return {'count': len(values), 'min': min(values), 'p25': _pct(values, .25), 'median': statistics.median(values),
            'p75': _pct(values, .75), 'max': max(values),
            'median_ms': statistics.median(values) / TICKS_PER_MS}


def cpu_shapes():
    groups = collections.defaultdict(list)
    for i in (1, 2, 3):
        for line in (CPU_DIR / ('guest-%d.log' % i)).read_text().splitlines():
            if line.startswith('T64CPUG,SAMPLE,'):
                r = _kv(line)
                groups[(r['op'], int(r['n']))].append(int(r['ticks']))
    return [dict(op=op, n=n, **_stats(v)) for (op, n), v in sorted(groups.items())]


def _delta(a, b):
    return (b - a) & 0xffffffff


def sp_shapes():
    ev = collections.defaultdict(list)
    for i in (1, 2, 3):
        cur = None
        for line in (SP_DIR / ('guest-%d.log' % i)).read_text().splitlines():
            if line.startswith('T64OCC,SAMPLE,'):
                r = _kv(line)
                cur = (int(r['direction']), int(r['width']), int(r['height'])) if int(r['mode']) == 0 else None
            elif line.startswith('T64OCC,SP,') and cur is not None:
                e = {k: int(v) for k, v in _kv(line).items()}
                upper = _delta(e['issue0'], e['done'])
                lower = max(0, _delta(e['issue0'], e['last']) - _delta(e['issue0'], e['first'])) if e['seen'] else 0
                ev[cur].append((lower, upper))
    out = []
    for (d, w, h), v in sorted(ev.items()):
        out.append(dict(direction=['to_dmem', 'from_dmem'][d], width=w, height=h, bytes=w * h, events=len(v),
                        lower_ticks=statistics.median(x[0] for x in v), upper_ticks=statistics.median(x[1] for x in v),
                        upper_p25=_pct([x[1] for x in v], .25), upper_p75=_pct([x[1] for x in v], .75)))
    return out


def cpu_events():
    """b-nt89 token-127 CPU event prices (avg of 2 trace runs): count/total ms per token, mean/p50 ms per event."""
    import csv
    out = []
    for r in csv.DictReader(EVENTS_CSV.open()):
        if r['run'] == 'avg':
            out.append(dict(event=r['event'], site=r['site'], count=float(r['count'] or 0), total_ms=float(r['total_ms']),
                            mean_ms=float(r['mean_ms']) if r['mean_ms'] else None, p50_ms=float(r['p50_ms']) if r['p50_ms'] else None))
    return out


def cpu_ops(path=None):
    """b-7bk.8.18.1 token-127 per-op CPU prices (avg of 2 trace runs): count/total ms per token, mean/p50 ms per op."""
    import csv
    return [dict(op=r['op'], group=r['group'], count=float(r['count'] or 0), total_ms=float(r['total_ms']),
                 mean_ms=float(r['mean_ms']) if r['mean_ms'] else None, p50_ms=float(r['p50_ms']) if r['p50_ms'] else None)
            for r in csv.DictReader((path or OPS_CSV).open()) if r['run'] == 'avg']


def cpu_op_exclusive():
    """b-7bk.8.18.1 CPU-exclusive remainders of the nested engram/rank-head stamps.

    Kept in the generated record so a regeneration cannot silently drop the
    ABBA r2/r3 overlap derivation that cpu_op_stamp_pricing.py asserts.
    """
    import importlib.util
    import sys
    if str(HERE.parents[1]) not in sys.path:
        sys.path.insert(0, str(HERE.parents[1]))
    spec = importlib.util.spec_from_file_location('derive_op_overlap', HERE / 'b7bk818' / 'derive_op_overlap.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    logs = [PRIVATE.parent / ('results/b-7bk8181-cpu-op-prices/log-%d-t.txt' % i) for i in (2, 3)]
    by_run = [mod.derive(p) for p in logs]
    values = {k: statistics.mean(r[k] for r in by_run) for k in by_run[0]}
    return {'evidence': 'PHYSICAL-CONSOLE-CAPTURE; ABBA trace runs r2/r3; no fitted residual',
            'method': 'subtract interval union of RSP COMMAND, already-priced CPU rsp_submit/cache_writeback, and nested argmax from enclosing op stamp',
            'derivation': 'codesign/tick_e2e/b7bk818/derive_op_overlap.py',
            'trace_logs': [str(p) for p in logs],
            'runs': len(by_run),
            'engram_cpu_exclusive_ms': values['engram_cpu_exclusive_ms'],
            'engram_excluded_nested_ms': values['engram_excluded_nested_ms'],
            'head_rank_cpu_exclusive_ms': values['head_rank_cpu_exclusive_ms'],
            'post_logits_head_excluded_nested_ms': values['post_logits_head_excluded_nested_ms'],
            'kv_dependent': False}


def main():
    rec = {'schema': 'tensor64-console-probe-v1', 'evidence': 'PHYSICAL-CONSOLE-CAPTURE', 'ticks_per_ms': TICKS_PER_MS,
           'cpu_capture_dir': str(CPU_DIR), 'sp_capture_dir': str(SP_DIR),
           'cpu': cpu_shapes(), 'sp_dma_geometry2': sp_shapes(),
           'cpu_events_token127': cpu_events(), 'cpu_events_csv': str(EVENTS_CSV),
           'cpu_ops_token127': cpu_ops(), 'cpu_ops_csv': str(OPS_CSV),
           'cpu_ops_token127_exclusive': cpu_op_exclusive(),
           # b-7bk.8.20: ops incl. PI fast set/clear (17/18); pos40 = prefill-regime trace (no PI fast/logits), its idx0 span fields are the untraced timed token
           'cpu_ops_pos127_b7bk820': cpu_ops(OPS_DIR820 / 'pos127_ops.csv'), 'cpu_ops_pos40_b7bk820': cpu_ops(OPS_DIR820 / 'pos40_ops.csv'), 'cpu_ops_pos190_b7bk820': cpu_ops(OPS_DIR820 / 'pos190_ops.csv'),
           'scope': 'warm, no RSP/PI contention; pooled over 3 guests (CPU: x2 data patterns x9 reps); lower=p25, upper=p75 of samples'}
    OUT.write_text(json.dumps(rec, indent=1) + '\n')
    for r in rec['cpu']:
        print(r['op'], r['n'], r['min'], r['median'], r['max'], '%.4f ms' % r['median_ms'])
    for r in rec['sp_dma_geometry2']:
        print(r['direction'], r['width'], r['height'], r['lower_ticks'], r['upper_ticks'])


if __name__ == '__main__':
    main()
