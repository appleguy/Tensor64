"""Parse T64PASS/T64PIWIN lines from the per-pass probe ROM (lever8-evidence --g3-tick-evidence, t64-tick-calib).

Per 16-token kv window w (tokens 16w..16w+15, kv = 127+16w+8.5 mean+1) and pass: wall ms/token and
CPU-observed span ms/token per service class (calls/token). CP0 spans, not exclusive device time.
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

HZ = 46_875_000
KINDS = ['chain_poll', 'pi_isr', 'rsp_submit', 'rsp_syncpoint_issue', 'rsp_flush', 'softmax', 'value_reduce',
         'rsp_sync_wait', 'q6', 'cache']


def parse(log: str):
    passes, pi = {}, {}
    for line in log.splitlines():
        m = re.search(r'T64PASS,win=(\d+),tok0=\d+,pass=(\d+),n=(\d+),wall=(\d+)((?:,k\d+=\d+/\d+)*)', line)
        if m:
            w, p, n, wall = map(int, m.groups()[:4])
            ks = {int(a): (int(b), int(c)) for a, b, c in re.findall(r',k(\d+)=(\d+)/(\d+)', m.group(5))}
            passes[(w, p)] = {'n': n, 'wall_ms': wall / n / HZ * 1e3,
                              **{KINDS[k]: {'ms': t / n / HZ * 1e3, 'calls': c / n} for k, (t, c) in ks.items()}}
            continue
        m = re.search(r'T64PIWIN,tok=(\d+),first_pass_off=(\d+),n=(\d+)((?:,[IC]\d+@\d+/p\d+)*)', line)
        if m:
            tok = int(m.group(1))
            ev = [(t, int(k), int(o) / HZ * 1e3, int(p)) for t, k, o, p in
                  re.findall(r',([IC])(\d+)@(\d+)/p(\d+)', m.group(4))]
            pi[tok] = {'first_pass_off_ms': int(m.group(2)) / HZ * 1e3, 'events': ev}
    return passes, pi


def parse_ps(log: str):
    """T64PS in-pass stamps -> {(tok, pass): [e0..e6 ms from token start, None if not reached]}. Slot 'pass' 1 = pass 0's tail (prepare of pass 1)."""
    out = {}
    for m in re.finditer(r'T64PS,tok=(\d+),pass=(\d+)((?:,e\d+=\d+)+)', log):
        e = [int(x) / HZ * 1e3 or None for x in re.findall(r'=(\d+)', m.group(3))]
        out[(int(m.group(1)), int(m.group(2)))] = e
    return out


def summary(passes, pi):
    wins = defaultdict(dict)
    for (w, p), v in passes.items():
        wins[w][p] = v
    out = {'passes': {f'w{w}': {str(p): {k: (round(x, 4) if isinstance(x, float) else x) for k, x in v.items()
                                           if not isinstance(x, dict)} | {k: {a: round(b, 4) for a, b in x.items()}
                                                                          for k, x in v.items() if isinstance(x, dict)}
                                 for p, v in sorted(ps.items())} for w, ps in sorted(wins.items())}}
    start = {}
    for w in range(8):
        toks = [pi[t] for t in range(16 * w, 16 * w + 16) if t in pi and pi[t]['events']]
        gaps = []
        for t in toks:
            iss = [e for e in t['events'] if e[0] == 'I']
            com = [e for e in t['events'] if e[0] == 'C']
            if iss and com:
                gaps.append((iss[0][2], com[0][2], t['first_pass_off_ms']))
        if gaps:
            n = len(gaps)
            start[f'w{w}'] = {'first_issue_ms': sum(g[0] for g in gaps) / n, 'first_complete_ms': sum(g[1] for g in gaps) / n,
                              'first_pass_begin_ms': sum(g[2] for g in gaps) / n, 'tokens': n}
    out['pi_startup'] = start
    return out


if __name__ == '__main__':
    passes, pi = parse(Path(sys.argv[1]).read_text(errors='replace'))
    print(json.dumps(summary(passes, pi), indent=1))
