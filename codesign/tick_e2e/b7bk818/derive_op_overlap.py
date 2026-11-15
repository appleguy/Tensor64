"""Derive CPU-exclusive portions of nested token-127 stamps from saved trace-ROM logs.

Only subtract intervals already represented by Tick: RSP command execution,
rsp_submit/flush, and cache writeback stamps; the rank-head envelope also
contains its independently stamped argmax loop. No elapsed residual is fitted.
Usage: PYTHONPATH=. python3 .../derive_op_overlap.py log-2-t.txt log-3-t.txt
"""
import json
import re
import statistics
import sys
from pathlib import Path

from benchmarks.n64.g3_champ16k_runtime_v1.rsp_clock_trace import parse_cpu_events

HZ = 46875000
CPU_ALREADY_MODELED = {'rsp_submit', 'cache_writeback'}


def covered_ticks(start, end, windows):
    """Union of known nested intervals, clipped to the enclosing op bracket."""
    total, prior = 0, start
    for a, b in sorted((max(start, a), min(end, b)) for a, b in windows if a < end and b > start):
        if b > prior:
            total += b - max(prior, a)
            prior = b
    return total


def derive(trace):
    text = Path(trace).read_text(errors='replace')
    parsed = parse_cpu_events(text, HZ)
    origin = parsed['origin_tick']
    commands = [((int(a) - origin) & 0xffffffff, (int(b) - origin) & 0xffffffff)
                for a, b in re.findall(r'T64RSPTRACE,COMMAND,index=\d+,start=(\d+),end=(\d+),groups=\d+', text)]
    cpu = [(e['start_ticks'], e['start_ticks'] + e['ticks'])
           for e in parsed['intervals'] if e['event'] in CPU_ALREADY_MODELED]
    ops = {e['op']: (e['start_ticks'], e['start_ticks'] + e['ticks']) for e in parsed['ops']}
    answer = {}
    for name, out_name in [('engram', 'engram_cpu_exclusive_ms'),
                           ('post_logits_head', 'head_rank_cpu_exclusive_ms')]:
        start, end = ops[name]
        nested = commands + cpu
        if name == 'post_logits_head':
            nested += [ops['post_logits_argmax']]
        skipped = covered_ticks(start, end, nested)
        answer[out_name] = (end - start - skipped) * 1000 / HZ
        answer[name + '_excluded_nested_ms'] = skipped * 1000 / HZ
    return answer


if __name__ == '__main__':
    by_run = [derive(path) for path in sys.argv[1:]]
    if len(by_run) != 2:
        raise SystemExit('require both independent traced ROM logs (ABBA r2 and r3)')
    print(json.dumps({'method': 'interval union of separately priced events, RSP commands and nested argmax',
                      'runs': len(by_run),
                      'values_ms': {k: statistics.mean(r[k] for r in by_run) for k in by_run[0]},
                      'run_values_ms': by_run}, indent=2))
