#!/usr/bin/env python3
"""Compare strict diagnostic guest/host routes, stage x CRC, and DMA-slot bank CRC.

Read-only: consumes one physical guest_usb.log and its diagnostic build's
oracle/host_route_diagnostics.txt. No console or hardware access.
The first mismatch is ordered by timed position, layer, loop, stage.
"""
from __future__ import annotations
import argparse
import json
import re
from pathlib import Path

def fields(line: str) -> dict[str, str]:
    return dict(re.findall(r'(\w+)=([^,\s]+)',line))

def analyze(guest: str, host: str, case: str) -> dict:
    phases=range(4)
    def stage_rows(raw: str, prefix: str) -> dict[tuple[int,int,int,int],str]:
        found={}
        for line in raw.splitlines():
            if not line.startswith(prefix+',X5_A2_STAGE,'): continue
            row=fields(line)
            if 'case' in row and row['case']!=case: continue
            if int(row['pos']) not in (124,125):continue
            k=tuple(int(row[n]) for n in ('pos','layer','loop','stage'))
            if k in found: raise ValueError(f'duplicate stage {k}')
            found[k]=row['xcrc'].lower()
        return found
    h=stage_rows(host,'HOST')
    g=stage_rows(guest,'T64BENCH')
    first=None
    missing=[]
    wrong=[]
    for pos in (124,125):
        for layer in range(10):
            for loop in range(2):
                for stage in phases:
                    k=(pos,layer,loop,stage)
                    if k not in h or k not in g:
                        missing.append({'key':k,'host':k in h,'guest':k in g})
                    elif h[k]!=g[k]:
                        wrong.append({'key':k,'host':h[k],'guest':g[k]})
                        if first is None:first=wrong[-1]
    slots=[];seen=set()
    for line in guest.splitlines():
        if not line.startswith('T64BENCH,X5_A2_SLOT,'):continue
        r=fields(line)
        if r.get('case')!=case:continue
        pos=int(r['pos']);layer=int(r['layer'])
        if pos not in (124,125):continue
        if (pos,layer) in seen:raise ValueError(f'duplicate slot {pos,layer}')
        seen.add((pos,layer))
        slots.append(dict(pos=pos,layer=layer,seen=int(r['seen']),
                          route=int(r['route']),shared=r['shared'],
                          expected_shared=r['expected_shared'],expert=r['expert'],
                          expected_expert=r['expected_expert'],
                          shared_match=r['shared'].lower()==r['expected_shared'].lower(),
                          expert_match=r['expert'].lower()==r['expected_expert'].lower()))
    def routes(raw: str, prefix: str):
        result={}
        for line in raw.splitlines():
            if not line.startswith(prefix+',X5_A2_ROUTE,'):continue
            r=fields(line)
            if 'case' in r and r['case']!=case:continue
            pos=int(r['pos'])
            if pos not in (124,125):continue
            result[pos]=[int(v) for v in r['routes'].split(',')] if ',' in r['routes'] else None
            # Standard route line uses a comma-delimited CSV vector, parsed independently below.
            rawroutes=line.split('routes=',1)[1].split(',margin_units=',1)[0]
            result[pos]=[int(v) for v in rawroutes.split(',')]
        return result
    hg=routes(host,'HOST');gg=routes(guest,'T64BENCH')
    # The host lines have no case field, so they are reusable for either steady case.
    route_mismatches=[]
    if hg or gg:
        for pos in (124,125):
            if pos not in hg or pos not in gg:
                route_mismatches.append(dict(pos=pos,reason='missing host or guest route'))
            else:
                for layer,(a,b) in enumerate(zip(hg[pos],gg[pos])):
                    if a!=b:route_mismatches.append(dict(pos=pos,layer=layer,host=a,guest=b))
    return {'schema':'t64_x5v6_a2_diag_host_guest_compare_v1',
            'case':case,'host_stage_count':len(h),'guest_stage_count':len(g),
            'missing_stage_samples':missing,'stage_mismatch_count':len(wrong),
            'first_stage_mismatch':first,'route_mismatches':route_mismatches,
            'slot_count':len(slots),'slot_missing':[(pos,l) for pos in (124,125) for l in range(10) if (pos,l) not in seen],
            'slot_mismatches':[r for r in slots if not r['seen'] or not r['shared_match'] or not r['expert_match']],
            'status':'PASS' if not missing and not wrong and not route_mismatches and len(slots)==20
                   and all(r['seen'] and r['shared_match'] and r['expert_match'] for r in slots)
                   else 'DIAGNOSTIC_MISMATCH_OR_INCOMPLETE'}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--guest',type=Path,required=True)
    ap.add_argument('--oracle',type=Path,required=True)
    ap.add_argument('--case',default='p5_steady')
    ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args()
    r=analyze(a.guest.read_text(errors='replace'),a.oracle.read_text(errors='replace'),a.case)
    if a.output.exists():ap.error('output is create-only')
    a.output.write_text(json.dumps(r,indent=2,sort_keys=True)+'\n')
    print(r['status'],r['first_stage_mismatch'],len(r['slot_mismatches']),len(r['route_mismatches']))
    if r['status']!='PASS':raise SystemExit(1)
if __name__=='__main__':main()
