#!/usr/bin/env python3
"""Strictly check warm duration, every soak/control block, and both writes."""
import re

def verify(text):
    records = {}
    for tag, fields in re.findall(r'T64BENCH,(PI_SWEEP_META|PI_SWEEP|PI_SWEEP_DONE|WARM_BEGIN|WARM_END|PI_WRITE),([^\r\n]*)', text):
        records.setdefault(tag, []).append(dict(p.split('=',1) for p in fields.split(',') if '=' in p))
    reasons = []
    try:
        assert len(records['WARM_BEGIN']) == len(records['WARM_END']) == len(records['PI_SWEEP_META']) == len(records['PI_SWEEP_DONE']) == 1
        end=records['WARM_END'][0]
        assert int(end['ticks']) >= 1800*int(end['hz']) and int(end['hz']) == 46875000
        meta=records['PI_SWEEP_META'][0]
        assert meta['set']=='W' and int(meta['configs'])==34
        rows=records['PI_SWEEP']; assert len(rows)==34
        for i,r in enumerate(rows):
            assert tuple(int(r[k]) for k in ('lat','pwd','pgs','rls')) == ((5,5,15,1) if i in (0,33) else (5,4,15,0))
            assert int(r['dma_bytes'])==65536 and int(r['dmas'])==512 and int(r['bytes'])==33554432
            assert int(r['readback_ok'])==1 and not any(int(r[k]) for k in ('bad_words','bad_dmas','timeouts'))
        wr=records['PI_WRITE']; assert len(wr)==2
        for i,r in enumerate(wr):
            assert tuple(int(r[k]) for k in ('lat','pwd','pgs','rls')) == (5,4,15,i)
            assert int(r['bytes'])==33554432 and int(r['bad_words'])==0 and int(r['timeouts'])==0
        done=records['PI_SWEEP_DONE'][0]; assert done['pass']=='1' and done['dom1_bad']=='0'
    except (KeyError, ValueError, AssertionError, IndexError) as exc:
        reasons.append(f'invalid/missing record or failed measurement: {exc!r}')
    return {'verdict':'FAIL' if reasons else 'PASS','reasons':reasons,'records':records}
