#!/usr/bin/env python3
"""Per-teacher temperature rescore of answer-heads (b-tox, sharp-but-wrong teachers).

For each answer token, logp_T(obs) = obs_logit/T - log(sum_i exp(logit_i/T)). Heads carry the exact top-128 logits,
logZ and captured_mass, so the sum is exact over the top-128 and the unseen tail (mass 1-captured) is modelled as
(V-128) equal tokens at the tail's mean log-mass; at T=1 this reproduces the stored logp exactly. T is fit on the
`fold == fit` rows (grid, total NLL) and answer BPB is reported at T=1 and T* on the `report` fold.
"""
import argparse
import json
import math
from pathlib import Path

GRID = [round(0.5 + 0.05 * i, 2) for i in range(0, 41)]  # 0.5 .. 2.5


def token_logp(h, T, vocab):
    z = h['logZ']
    obs = h['observed_logp'] + z
    tops = [t['logit'] for t in h['top128']]
    terms = [x / T for x in tops]
    m = max(terms)
    s = math.fsum(math.exp(x - m) for x in terms)
    tail = max(0.0, 1.0 - h['captured_mass'])
    n = max(1, vocab - 128)
    if tail > 1e-12:
        tail_logit = z + math.log(tail / n)  # per-token tail logit (mean log-mass, flat)
        s += n * math.exp(tail_logit / T - m)
    return obs / T - (m + math.log(s))


def window_nll(win, T, vocab):
    return -math.fsum(token_logp(h, T, vocab) for h in win['heads'])


def rescore(windows, panel, vocab, grid=GRID):
    nll = {T: [window_nll(w, T, vocab) for w in windows] for T in grid}
    nbytes = [len(r['answer'].encode('utf8')) for r in panel]
    fit = [i for i, r in enumerate(panel) if r.get('fold', 'fit') == 'fit']
    rep = [i for i, r in enumerate(panel) if r.get('fold', 'report') == 'report']
    best = min(grid, key=lambda T: math.fsum(nll[T][i] for i in fit))
    bpb = lambda T, idx: math.fsum(nll[T][i] for i in idx) / math.log(2) / sum(nbytes[i] for i in idx)
    return {'vocab': vocab, 'T_star': best, 'fit_rows': len(fit), 'report_rows': len(rep),
            'report_bpb_T1': bpb(1.0, rep), 'report_bpb_Tstar': bpb(best, rep),
            'fit_bpb_T1': bpb(1.0, fit), 'fit_bpb_Tstar': bpb(best, fit),
            'tail_mass_mean': math.fsum(max(0.0, 1 - h['captured_mass']) for w in windows for h in w['heads']) / sum(len(w['heads']) for w in windows),
            'curve_fit': {str(T): bpb(T, fit) for T in grid}}


def main():
    from summarize_single_reference import iter_windows
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--heads', type=Path, required=True)
    p.add_argument('--panel', type=Path, required=True, help='jsonl with prompt/answer/fold, same order as the scored windows')
    p.add_argument('--vocab', type=int, required=True, help='teacher vocabulary size')
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    panel = [json.loads(l) for l in a.panel.read_text(encoding='utf8').splitlines() if l.strip()]
    windows = list(iter_windows(a.heads))
    if len(windows) != len(panel):
        raise ValueError('window/panel count mismatch')
    a.out.write_text(json.dumps(rescore(windows, panel, a.vocab), indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
