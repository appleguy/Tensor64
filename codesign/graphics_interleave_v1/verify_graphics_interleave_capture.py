#!/usr/bin/env python3
"""STRICT host decoder for the not-yet-built graphics probe.

Expected UART/USB lines: T64GFX,START,id=<sha256-prefix>,cases=18,reps=5
  T64GFX,CASE,id=<frozen case index 0..17>,rep=<0..4>,
    ticks=<integer>,baseline_ticks=<integer>,write_crc32=<8hex>,
    fb_crc32=<8hex>,data_ok=1,vi_restored=1,ri_unchanged=1
  T64GFX,DONE,cases=18,records=90,status=passed,crc32=<8hex>
CRC32 is accumulated over exact UTF-8 CASE lines INCLUDING newline.
All metadata and records must be present; no incomplete/unverified accepted.
No console I/O, no ROM flashing, no timing estimation from USB duration.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import re
import sys
import zlib
from pathlib import Path

PREFIX='T64GFX,'
def _fields(line):
    pieces=line.rstrip('\n').split(',')
    if len(pieces)<2 or pieces[0]!='T64GFX':raise ValueError('not T64GFX')
    d={}
    for item in pieces[2:]:
        if '=' not in item:raise ValueError('unparseable field')
        k,v=item.split('=',1)
        if not k or k in d:raise ValueError('missing or repeated field')
        d[k]=v
    return pieces[1],d


def verify(text:str, predictions:dict, reps:int=5)->dict:
    want=predictions['probe_cases']
    if len(want)!=18:raise ValueError('wrong frozen probe matrix')
    lines=text.splitlines(keepends=True)
    records={}
    header=None
    end=None
    crc=0
    unknown=[]
    for line in lines:
        if not line.startswith(PREFIX):
            continue
        ty,f=_fields(line)
        if ty=='START':
            if header is not None or records or end is not None:raise ValueError('duplicate/late START')
            header=f
            if f.get('schema')!='t64_graphics_v1':raise ValueError('bad schema')
            if int(f.get('cases','-1'))!=len(want) or int(f.get('reps','-1'))!=reps:raise ValueError('bad header dimensions')
            if f.get('count_hz')!='46875000':raise ValueError('unexpected count clock')
        elif ty=='CASE':
            if header is None or end is not None:raise ValueError('case outside capture')
            ix=int(f.get('id','-1'))
            rep=int(f.get('rep','-1'))
            if not(0<=ix<len(want) and 0<=rep<reps):raise ValueError('unexpected case / repetition')
            if (ix,rep) in records:raise ValueError('duplicate repetition')
            if f.get('placement')!=want[ix]['placement'] or f.get('variant')!=want[ix]['variant']:
                raise ValueError('frozen case/placement mismatch')
            if int(f.get('ticks','0'))<=0 or int(f.get('baseline_ticks','0'))<=0:
                raise ValueError('nonpositive count')
            if f.get('data_ok')!='1' or f.get('vi_restored')!='1' or f.get('ri_unchanged')!='1':
                raise ValueError('guest safety or data check failed')
            for k in ('write_crc32','fb_crc32'):
                if not re.fullmatch(r'[0-9a-fA-F]{8}',f.get(k,'')):raise ValueError('missing CRC')
            records[(ix,rep)]=f
            crc=zlib.crc32(line.encode('utf-8'),crc)
        elif ty=='DONE':
            if header is None or end is not None:raise ValueError('bad DONE order')
            end=f
        elif ty=='ERROR':
            raise ValueError('guest ERROR: '+line.rstrip())
        else:unknown.append(ty)
    if unknown:raise ValueError('unknown T64GFX lines: '+str(unknown))
    if header is None or end is None:raise ValueError('missing START or DONE')
    if len(records)!=len(want)*reps:raise ValueError('lost cases/repetitions')
    if end.get('status')!='passed' or int(end.get('cases','-1'))!=len(want) or int(end.get('records','-1'))!=len(records):
        raise ValueError('DONE failed/mismatched')
    if end.get('crc32','').lower()!=format(crc,'08x'):raise ValueError('capture CRC mismatch')
    observed=[]
    for i,p in enumerate(want):
        values=[int(records[i,j]['ticks']) for j in range(reps)]
        baselines=[int(records[i,j]['baseline_ticks']) for j in range(reps)]
        observed.append({'id':i,'load':p['load'],'variant':p['variant'],'placement':p['placement'],
             'mean_ms':sum(values)/len(values)/46875.,
             'mean_baseline_ms':sum(baselines)/len(baselines)/46875.,
             'sim_delta_ms':p['delta_ms_token'],
             'observed_delta_ms':(sum(values)-sum(baselines))/len(values)/46875.,
             'source':'MEASURED-PHYS guest CP0 Count, only after real console capture'})
    return {'status':'passed','case_count':len(want),'records':len(records),'crc32':format(crc,'08x'),
            'observed':observed,
            'warning':'Probe case wall clock cannot establish CDB3 token impact unless timing window runs CDB3 schedule.'}


def main():
    a=argparse.ArgumentParser()
    a.add_argument('capture',type=Path)
    a.add_argument('--predictions',type=Path,default=Path(__file__).resolve().parent/'predictions_frozen_v1.json')
    a.add_argument('--json',type=Path)
    args=a.parse_args()
    try:
        pred=json.loads(args.predictions.read_text())
        result=verify(args.capture.read_text(),pred)
    except (ValueError,KeyError,OSError) as e:
        print('STRICT FAIL:',e,file=sys.stderr)
        return 1
    print('STRICT PASS:',result['case_count'],'cases',result['records'],'records')
    if args.json:args.json.write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    return 0


if __name__=='__main__':sys.exit(main())
