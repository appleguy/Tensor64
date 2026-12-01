"""Fail-closed route comparison for future HOST ABI audits.

Margins and IDs are reference observations, not a route-forcing policy.
"""
import math
import torch


def compare_routes(reference, candidate, epsilon=0.01):
    if not math.isfinite(epsilon) or epsilon <= 0:
        raise ValueError('epsilon must be finite and positive')
    if not reference or not candidate:
        raise ValueError('empty router trace')
    if len(reference) != len(candidate):
        raise ValueError('router call count mismatch')
    flips = []
    for call, (a, b) in enumerate(zip(reference, candidate)):
        if a['router'] != b['router']:
            raise ValueError('router identity mismatch')
        ai, bi = a['ids'], b['ids']
        am, bm = a['margin'], b['margin']
        if ai.shape != bi.shape or ai.ndim != 2 or ai.shape[1] != 1:
            raise ValueError('router ID shape mismatch')
        if am.shape != (ai.shape[0],) or bm.shape != am.shape:
            raise ValueError('router margin shape mismatch')
        if not torch.isfinite(am).all() or not torch.isfinite(bm).all():
            raise ValueError('nonfinite router margin')
        if (am < 0).any() or (bm < 0).any():
            raise ValueError('negative router margin')
        for pos in torch.nonzero((ai != bi).reshape(-1), as_tuple=False).reshape(-1).tolist():
            flips.append({'router_call': call, 'router': a['router'], 'position': pos,
                          'reference_id': int(ai[pos, 0]), 'candidate_id': int(bi[pos, 0]),
                          'reference_margin': float(am[pos]), 'candidate_margin': float(bm[pos])})
    return flips, all(f['reference_margin'] < epsilon for f in flips)
