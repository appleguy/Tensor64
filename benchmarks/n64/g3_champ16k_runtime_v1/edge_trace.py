#!/usr/bin/env python3
"""Convert captured CPU-observed G3 edges to Perfetto instant events.

Loss is explicitly retained in metadata; this does not reconstruct missing
edges, RSP execution time, or true physical PI bus-idle intervals.
"""
import argparse
import json
import re
from pathlib import Path

LINE = re.compile(r'T64EDGE,EVENT,tick=(\d+),event=(\d+),id=(\d+),detail=(\d+),irq=(\d+)')
META = re.compile(r'T64EDGE,META,timer=(\d+),main=(\d+),irq=(\d+),lost_main=(\d+),lost_irq=(\d+)')
NAMES = {1:'shared PI issue', 2:'logical PI complete', 3:'PI IRQ enter', 4:'PI IRQ exit',
         5:'SD read begin', 6:'SD read end', 9:'RSPQ submit', 10:'RSPQ wait begin',
         11:'RSPQ wait end', 12:'CPU phase begin', 13:'CPU phase end',
         14:'load fence begin', 15:'load fence end', 16:'cache begin', 17:'cache end',
         18:'slot state', 19:'layer pass begin', 20:'layer pass end',
         21:'SD PI wait begin', 22:'SD PI wait end', 23:'Engram begin', 24:'Engram end',
         25:'SD job begin', 26:'SD job end', 65:'shared issue observed',
         66:'expert issue observed', 67:'shared completion observed',
         68:'expert completion observed', 69:'no-issue decision',
         120:'GEMV enqueue observed', 121:'GEMV sync completion observed'}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('log',type=Path); ap.add_argument('output',type=Path)
    ap.add_argument('--require-complete', action='store_true',
                    help='reject loss or inconsistent producer counts; does not imply all event kinds are instrumented')
    a=ap.parse_args(); text=a.log.read_text(); metas=META.findall(text); rows=LINE.findall(text)
    if len(metas)!=1 or not rows: raise SystemExit('missing or ambiguous edge capture')
    mode,main_n,irq_n,lost_main,lost_irq=map(int,metas[0]); rows=[tuple(map(int,r)) for r in rows]
    if len(rows)!=main_n+irq_n: raise SystemExit('truncated edge output')
    if a.require_complete:
        if lost_main or lost_irq:
            raise SystemExit('edge capture lost records')
        if any(row[4] not in (0,1) for row in rows):
            raise SystemExit('invalid edge producer')
        if sum(row[4] == 0 for row in rows)!=main_n or sum(row[4] == 1 for row in rows)!=irq_n:
            raise SystemExit('edge producer counts do not match metadata')
        # The capture covers less than half the Count range; modular deltas
        # preserve order across wrap while rejecting backward timestamps.
        if any(((b[0]-a[0]) & 0xffffffff) >= 0x80000000 for a,b in zip(rows,rows[1:])):
            raise SystemExit('edge timestamps out of order')
    # Diagnostic GEMV events describe host enqueue and a later syncpoint.
    # Reject missing, duplicate, or mismatched pairs when strict mode is used.
    if a.require_complete:
        pending = {}
        seen_ids = set()
        for _, kind, ident, detail, irq in rows:
            if kind == 120:
                if irq or detail not in (0, 2, 3) or ident in seen_ids:
                    raise SystemExit('invalid GEMV enqueue observation')
                seen_ids.add(ident)
                pending[ident] = detail
            elif kind == 121:
                if irq or pending.pop(ident, None) != detail:
                    raise SystemExit('unmatched GEMV sync observation')
        if pending:
            raise SystemExit('missing GEMV sync observation')
    events=[]; tracks={1:'PI observations',2:'RSPQ observations',3:'CPU phase observations',4:'PI IRQ'}
    for tid,name in tracks.items():
        events.append({'name':'thread_name','ph':'M','pid':1,'tid':tid,'args':{'name':name}})
    origin=rows[0][0]
    for tick,kind,ident,detail,irq in rows:
        if kind in (3,4): tid=4
        elif kind in (9,10,11,120,121): tid=2
        elif kind in (1,2,14,15,18,21,22,65,66,67,68,69): tid=1
        else: tid=3
        events.append({'name':NAMES.get(kind,f'event {kind}'),'cat':'observed edges',
                       'ph':'i','s':'t','pid':1,'tid':tid,
                       'ts':((tick-origin)&0xffffffff)/46.875,
                       'args':{'count':tick,'event':kind,'id':ident,'detail':detail,'irq':irq}})
    a.output.write_text(json.dumps({'traceEvents':events,'displayTimeUnit':'ms',
        'metadata':{'timer':mode,'main_events':main_n,'irq_events':irq_n,
                    'lost_main':lost_main,'lost_irq':lost_irq,
                    'warning':'Partial first-token CPU observations; inspect loss counts; not PI bus or RSP execution spans.'}},separators=(',',':'))+'\n')
if __name__=='__main__': main()
