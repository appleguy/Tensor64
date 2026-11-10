#!/usr/bin/env python3
"""Validate the soak independently of the subsequent write-test failure."""
import re
import sys
from pathlib import Path

def verify(text):
    records={}
    for tag,fields in re.findall(r'T64BENCH,(WARM_BEGIN|WARM_END|PI_SWEEP_META|PI_SWEEP|PI_SWEEP_DONE),([^\r\n]*)',text):
        records.setdefault(tag,[]).append(dict(p.split('=',1) for p in fields.split(',') if '=' in p))
    reasons=[]
    try:
        assert len(records['WARM_BEGIN'])==len(records['WARM_END'])==len(records['PI_SWEEP_META'])==1
        warm=records['WARM_END'][0];assert int(warm['hz'])==46875000 and int(warm['ticks'])>=1800*int(warm['hz'])
        meta=records['PI_SWEEP_META'][0]; assert meta['set']=='W' and int(meta['configs'])==34
        done=records['PI_SWEEP_DONE']; assert len(done)==1 and done[0]['dom1_bad']=='0'
        rows=records['PI_SWEEP']; assert len(rows)==34
        for i,row in enumerate(rows):
            assert tuple(int(row[k]) for k in ('lat','pwd','pgs','rls'))==((5,5,15,1) if i in (0,33) else (5,4,15,0))
            assert int(row['dma_bytes'])==65536 and int(row['dmas'])==512 and int(row['bytes'])==33554432
            assert int(row['start_off'])==0 and int(row['load'])==0
            assert int(row['readback_ok'])==1 and not any(int(row[k]) for k in ('bad_words','bad_dmas','timeouts'))
    except (AssertionError,KeyError,ValueError,IndexError) as exc: reasons.append(f'bad/missing soak record: {exc!r}')
    return {'verdict':'FAIL' if reasons else 'PASS','reasons':reasons,'warm_ticks':records.get('WARM_END'), 'rows':len(records.get('PI_SWEEP',[])), 'candidate_bytes':32*33554432}

if __name__=='__main__':
    import json
    result=verify(Path(sys.argv[1]).read_text(errors='replace'))
    print(json.dumps(result,indent=2))
    raise SystemExit(result['verdict']!='PASS')
