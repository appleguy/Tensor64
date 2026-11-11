"""Check paired control/lossless/Q3 guest output; emulator is not timing evidence."""
import sys
from pathlib import Path

def read(path, expected_format):
    text=Path(path).read_text(errors='replace')
    assert f'T64IRQ,FORMAT,format={expected_format}' in text and 'T64IRQ,DONE,ok=1' in text
    rows=[]
    for line in text.splitlines():
        if not line.startswith('T64IRQ,SAMPLE,'): continue
        entry=dict(part.split('=',1) for part in line.split(',')[2:])
        for key in ('fixture','mode','trial','tiles','errors'): entry[key]=int(entry[key])
        assert entry['errors']==0
        rows.append(entry)
    assert len(rows)==48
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
print('PASS: 3 x 48 Ares samples; Q4/lossless CRCs equal; Q3 matches guest integer oracle')
