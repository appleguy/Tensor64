#!/usr/bin/env python3
"""Require control-fast-fast-control, complete exact readbacks and clean restore."""
import re

def verify(text):
    records = {}
    for tag, fields in re.findall(r'T64BENCH,(PI_WRITE|PI_SWEEP_DONE),([^\r\n]*)', text):
        records.setdefault(tag, []).append(dict(p.split('=',1) for p in fields.split(',') if '=' in p))
    reasons=[]
    try:
        rows=records['PI_WRITE']; assert len(rows)==4
        for row,(pwd,rls) in zip(rows,[(5,1),(4,0),(4,1),(5,1)]):
            assert tuple(int(row[k]) for k in ('lat','pwd','pgs','rls'))==(5,pwd,15,rls)
            assert int(row['bytes'])==33554432 and not int(row['bad_words']) and not int(row['timeouts'])
        done=records['PI_SWEEP_DONE']; assert len(done)==1 and done[0]['pass']=='1' and done[0]['dom1_bad']=='0'
    except (KeyError,ValueError,AssertionError,IndexError) as exc:
        reasons.append(f'invalid/missing record or failed measurement: {exc!r}')
    return {'verdict':'FAIL' if reasons else 'PASS','reasons':reasons,'records':records}
