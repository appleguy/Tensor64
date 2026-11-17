#!/usr/bin/env python3
"""tick_plan_price must reproduce codesign/event_sim quant_decode_cost.token_row (b-nw4x0) for the shared formats.
Run with the t64-event-sim venv from the repo root: PYTHONPATH=. python experiments/quant_sweep/test_tick_plan_price.py"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tick_plan_price as T  # noqa: E402


def test_matches_b_nw4x0():
    try:
        from codesign.event_sim import checkpoint_tick as ct
        from codesign.event_sim import quant_decode_cost as q
    except Exception as e:  # pragma: no cover
        print('skip (codesign.event_sim not importable):', e)
        return
    g = ct.load_geometries()['PleIAs/Monad']
    assert abs(T.PI_TICKS_PER_BYTE - ct.CURRENT_PI_TICKS_PER_BYTE) < 1e-12 and T.TICKS_PER_MS == ct.TICKS_PER_MS
    for ctx in (32, 48, 64):
        ev = {e['name']: e['ms'] for e in ct.predict(g, ctx)['events'] if e['name'].startswith('attention_')}
        for k, v in T.ATTN[ctx].items():
            assert abs(ev['attention_' + k] - v) < 1e-9, (ctx, k)
    # W8 row LPV and W16: identical bytes and ms (Tick counts the head like a body matrix)
    for mine, theirs in (('w8_lpv_row', 'w8_row_lpv'), ('w16_row', 'w16_q15')):
        r, t = T.plan_cost({'default': mine}, head=mine), q.token_row(g, theirs, 64)
        assert r['bytes'] == t['pi_bytes'], (mine, r['bytes'], t['pi_bytes'])
        for a, b in (('pi_ms', 'pi_ms'), ('sp_ms', 'sp_dma_ms'), ('rsp_ms', 'rsp_ms'), ('token_ms', 'token_ms_overlap')):
            assert abs(r[a] - t[b]) < 0.01, (mine, a, r[a], t[b])
    # W4 g32: Tick has no fp16 row base; ours adds 2 B/row (+376,832 B), everything else identical
    r, t = T.plan_cost({'default': 'w4_g32'}, head='w4_g32'), q.token_row(g, 'w4_g32_rsp', 64)
    assert r['bytes'] - t['pi_bytes'] == 2 * (64 * (4 * 256 + 2 * 768 + 256) + 8192)
    assert abs(r['rsp_ms'] - t['rsp_ms']) < 0.01 and abs(r['attention_ms'] - t['attention_ms']) < 0.01


if __name__ == '__main__':
    test_matches_b_nw4x0(); print('ok')
