#!/usr/bin/env python3
"""Compare paired E3 answer BPB across seeds and the seed-1996 CE control."""
import argparse
import json
import math
from pathlib import Path
import numpy as np


def compare(seqkd, ce):
    if set(seqkd) != set(range(1996, 2004)) or set(ce) != {'p16', 'c16'}:
        raise ValueError('expected eight paired seeds and both CE controls')
    documents = [seqkd[s][arm] for s in sorted(seqkd) for arm in ('p16', 'c16')] + [ce['p16'], ce['c16']]
    if any(d['diagnostic_partial'] for d in documents) or len({d['panel_sha256'] for d in documents}) != 1:
        raise ValueError('partial or mismatched panel')
    sizes = [[(r['index'], r['bytes']) for r in d['per_prompt']] for d in documents]
    if not sizes[0] or any(s != sizes[0] for s in sizes) or [i for i, _ in sizes[0]] != list(range(len(sizes[0]))):
        raise ValueError('mismatched prompt indices or bytes')
    total_bytes = sum(b for _, b in sizes[0])
    if total_bytes <= 0 or any(b <= 0 for _, b in sizes[0]):
        raise ValueError('invalid answer bytes')
    def bpb(d):
        nll = sum(r['nll_nats'] for r in d['per_prompt'])
        if not math.isfinite(nll): raise ValueError('nonfinite answer NLL')
        return nll / (math.log(2) * total_bytes)
    values = {s:{arm:bpb(seqkd[s][arm]) for arm in ('p16', 'c16')} for s in sorted(seqkd)}
    control = {arm:bpb(ce[arm]) for arm in ('p16', 'c16')}
    deltas = np.array([values[s]['c16'] - values[s]['p16'] for s in sorted(values)])
    rng = np.random.default_rng(1996)
    resampled = rng.choice(deltas, size=(10000, len(deltas)), replace=True).mean(axis=1)
    return {
        'panel_sha256': documents[0]['panel_sha256'], 'panel_rows': len(sizes[0]),
        'seqkd_answer_bpb': values, 'c16_minus_p16_by_seed': {s: float(d) for s, d in zip(sorted(values), deltas)},
        'mean_c16_minus_p16': float(deltas.mean()), 'sample_sd_c16_minus_p16': float(deltas.std(ddof=1)),
        'paired_sign_count': {'negative': int((deltas < 0).sum()), 'zero': int((deltas == 0).sum()), 'positive': int((deltas > 0).sum())},
        'exploratory_seed_bootstrap_mean_95pct': np.quantile(resampled, [0.025, 0.975]).tolist(),
        'bootstrap_seed': 1996, 'bootstrap_replicates': 10000,
        'interval_note': 'Exploratory percentile interval resampling eight paired seeds; conditional on this fixed panel, not a confirmatory significance claim.',
        'ce_only_answer_bpb_1996': control, 'ce_only_c16_minus_p16_1996': control['c16'] - control['p16'],
        'seqkd_minus_ce_1996': {arm: values[1996][arm] - control[arm] for arm in ('p16', 'c16')},
    }


def main():
    p = argparse.ArgumentParser(); p.add_argument('--root', type=Path, required=True); p.add_argument('--out', type=Path, required=True); a = p.parse_args()
    def load(path): return json.loads(path.read_text(encoding='utf-8'))
    seqkd = {s:{arm:load(a.root / (f'train-{s}-{arm}' if s < 1998 else f'answer-bpb-extended/seed{s}-{arm}') / 'answer-bpb.json') for arm in ('p16','c16')} for s in range(1996, 2004)}
    ce = {arm:load(a.root / f'answer-bpb-extended/ce-only-seed1996-{arm}/answer-bpb.json') for arm in ('p16','c16')}
    result = compare(seqkd, ce)
    with a.out.open('x', encoding='utf-8') as f: json.dump(result, f, indent=2)
    print(json.dumps(result, indent=2))

if __name__ == '__main__': main()
