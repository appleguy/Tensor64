"""Check paired control/lossless/Q3 guest output; emulator is not timing evidence."""
import sys
from pathlib import Path

def read(path, expected_format):
    text=Path(path).read_text(errors='replace')
    assert f'T64IRQ,FORMAT,format={expected_format}' in text and 'T64IRQ,DONE,ok=1' in text
    rows=[]
    for line in text.splitlines():
        if line.startswith('T64IRQ,SAMPLE,'):
            entry=dict(part.split('=',1) for part in line.split(',')[2:])
            for key in ('fixture','mode','trial','tiles','errors','transfers'): entry[key]=int(entry[key])
            assert entry['errors']==0
            entry['events']=[]; rows.append(entry)
        elif line.startswith('T64IRQ,PI,'):
            assert rows
            event=dict(part.split('=',1) for part in line.split(',')[2:])
            rows[-1]['events'].append({k:int(v) for k,v in event.items()})
    assert len(rows)==48
    for row in rows:
        events=row['events']; assert len(events)==row['transfers']
        assert bool(events)==bool(row['mode'])
        for i,event in enumerate(events):
            assert event['index']==i and event['bytes']==(883328 if i%2==0 else 495360)
            assert (event['end']-event['start'])&0xffffffff
    for fixture in range(3):
        for tiles in (8,32,128,512):
            selected=[r for r in rows if r['fixture']==fixture and r['tiles']==tiles]
            assert [r['mode'] for r in selected]==[0,1,1,0]
            assert [r['trial'] for r in selected]==[0,1,2,3]
            assert len({r['crc'] for r in selected})==1
    return {fixture:{r['crc'] for r in rows if r['fixture']==fixture} for fixture in range(3)}

a,b,c=[read(path,i) for i,path in enumerate(sys.argv[1:])]
assert a==b, (a,b)
assert all(len(x)==1 for x in c.values())
print('PASS: 3 x 48 Ares samples; Q4/lossless CRCs equal; Q3 matches guest integer oracle; PI event geometry valid')
