#!/usr/bin/env python3
"""BPB from nemotron_single_reference.py answer heads (llama.cpp path), same definition as score_refs_vllm.py:
answer-only (no EOT) nats / ln2 / answer bytes, at T=1 and at the fit-fold temperature T* (top-128 + flat tail)."""
import json, math, sys
from score_refs_vllm import tok_logp, GRID


def main(heads_path, rows_path, vocab):
    d = json.load(open(heads_path))
    rows = [json.loads(l) for l in open(rows_path) if l.strip()]
    toks = [[(h['observed_logp'], [x['logprob'] for x in h['top128']]) for h in w['heads']] for w in d['windows']]
    fold = [r.get('fold', 'report') for r in rows]
    nb = [len(r['answer'].encode('utf8')) for r in rows]
    nll = lambda T, i: -math.fsum(tok_logp(o, t, T, vocab) for o, t in toks[i])
    fit = [i for i, f in enumerate(fold) if f == 'fit'] or list(range(len(rows)))
    rep = [i for i, f in enumerate(fold) if f == 'report'] or list(range(len(rows)))
    best = min(GRID, key=lambda T: math.fsum(nll(T, i) for i in fit))
    bpb = lambda T, idx: math.fsum(nll(T, i) for i in idx) / math.log(2) / sum(nb[i] for i in idx)
    print(json.dumps({'heads': heads_path, 'rows': len(rows), 'T_star': best, 'report_bpb_T1': bpb(1.0, rep), 'report_bpb_Tstar': bpb(best, rep)}))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]))
