#!/usr/bin/env python3
"""Compute and pair teacher answer BPB from single-prefix native outputs."""
import argparse
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics
from summarize_single_reference import iter_windows

PANEL_SHA = '5593b9d1ff926eaf3ad2ce0ed2e963d77a026144e80fa6c045985a5380aaecd1'


def score(panel, path):
    windows = iter_windows(path)
    rows = []
    for index, (answer, win) in enumerate(zip(panel, windows)):
        if win['window'] != index or not win['heads']: raise ValueError('window alignment mismatch')
        lps = []
        for pos, h in enumerate(win['heads']):
            if h['position'] != pos or not math.isfinite(h['observed_logp']) or h['observed_logp'] > 1e-7:
                raise ValueError('invalid observed token log probability')
            if len(h['top128']) != 128: raise ValueError('invalid top-128 count')
            mass = math.fsum(math.exp(t['logit'] - h['logZ']) for t in h['top128'])
            if not math.isfinite(mass) or not 0 <= mass <= 1.000000001 or abs(mass - h['captured_mass']) > 1e-7:
                raise ValueError('captured mass mismatch')
            lps.append(h['observed_logp'])
        nbytes = len(answer['answer'].encode('utf8'))
        if not nbytes: raise ValueError('empty answer')
        nll = -math.fsum(lps)
        rows.append({'index': index, 'bytes': nbytes, 'answer_tokens': len(lps), 'nll_nats': nll,
                     'answer_bpb': nll / math.log(2) / nbytes})
    try: next(windows)
    except StopIteration as done: expected = done.value
    else: raise ValueError('extra windows')
    if len(rows) != len(panel) or expected != sum(x['answer_tokens'] for x in rows):
        raise ValueError('missing windows or position count mismatch')
    nbytes = sum(x['bytes'] for x in rows)
    nll = math.fsum(x['nll_nats'] for x in rows)
    tokens = sum(x['answer_tokens'] for x in rows)
    return {'rows': len(rows), 'answer_bytes': nbytes, 'answer_tokens': tokens, 'answer_nll_nats': nll,
            'nll_per_token': nll/tokens, 'answer_bpb': nll/math.log(2)/nbytes, 'per_prompt': rows}


def compare(panel, paths):
    docs = {name: score(panel, path) for name, path in paths.items()}
    pairs = {}
    for a, b in itertools.combinations(docs, 2):
        diffs = [y['answer_bpb']-x['answer_bpb'] for x, y in zip(docs[a]['per_prompt'], docs[b]['per_prompt'])]
        pairs[b+'-minus-'+a] = {'mean_row_bpb_delta': statistics.mean(diffs),
                                'se_row_bpb_delta': statistics.stdev(diffs)/math.sqrt(len(diffs)) if len(diffs)>1 else None,
                                'corpus_bpb_delta': docs[b]['answer_bpb']-docs[a]['answer_bpb'],
                                'per_row_bpb_delta': diffs}
    return {'panel_sha256': PANEL_SHA, 'teachers': docs, 'pairs': pairs}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--panel', type=Path, required=True)
    p.add_argument('--nemotron', type=Path)
    p.add_argument('--mellum', type=Path)
    p.add_argument('--qwen', type=Path)
    p.add_argument('--teacher', choices=('nemotron', 'mellum', 'qwen', 'ling', 'gemma', 'xing', 'granite'))
    p.add_argument('--result', type=Path)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    data = a.panel.read_bytes()
    if hashlib.sha256(data).hexdigest() != PANEL_SHA: raise ValueError('panel SHA mismatch')
    panel = [json.loads(line) for line in data.decode('utf8').splitlines() if line.strip()]
    if len(panel) != 391: raise ValueError('panel count mismatch')
    paths = {'nemotron': a.nemotron, 'mellum': a.mellum, 'qwen': a.qwen}
    if a.teacher:
        if not a.result or any(paths.values()): p.error('--teacher requires --result only')
        paths = {a.teacher: a.result}
    elif a.result or not all(paths.values()): p.error('provide all three teacher results, or --teacher and --result')
    for path in paths.values():
        with path.open(encoding='utf8') as f: prefix = f.read(256)
        if '"targets":"answer_only"' not in prefix: raise ValueError('result does not certify answer-only targets')
    result = ({'panel_sha256': PANEL_SHA, 'teacher': a.teacher, **score(panel, a.result)}
              if a.teacher else compare(panel, paths))
    with a.out.open('x', encoding='utf8') as f: json.dump(result, f, indent=2, allow_nan=False)


if __name__ == '__main__': main()
