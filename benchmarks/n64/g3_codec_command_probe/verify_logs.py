"""Check paired control/lossless/Q3 guest output; emulator is not timing evidence."""
import sys
import hashlib
import zlib
from pathlib import Path

def check_visits(item):
    """Require two explicit, equal CRCs for the same synthetic activation."""
    assert item['visits'] == '2'
    first, second = item['output_crc'], item['output_crc_visit1']
    assert len(first) == 8 and all(c in '0123456789abcdef' for c in first)
    assert second == first

def read(path, expected_format, rom_path):
    text=Path(path).read_text(errors='replace')
    assert f'T64IRQ,FORMAT,format={expected_format}' in text and 'T64IRQ,DONE,ok=1' in text
    assert text.splitlines().count('T64IRQ,LEGACY,passes=2,rows=32,errors=0') == 1
    if expected_format == 1:
        assert text.splitlines().count('T64IRQ,MIXED,groups=4,errors=0') == 1
    start = next(line for line in text.splitlines() if line.startswith("T64IRQ,START,"))
    fields = dict(part.split("=",1) for part in start.split(",")[2:])
    sizes = (int(fields["shared_bytes"]), int(fields["expert_bytes"]))
    rom = Path(rom_path).read_bytes()
    assert f"ROM_SHA256={hashlib.sha256(rom).hexdigest()}" in text
    for i, key in enumerate(("shared_crc", "expert_crc")):
        start = 0x200000 + (sizes[0] if i else 0)
        record = rom[start:start+sizes[i]]
        assert len(record)==sizes[i] and record[:8]==b"T64REC01"
        assert int(fields[key],16)==zlib.crc32(record)
    assert all(n > 0 and n % 64 == 0 for n in sizes)
    chain = next(line for line in text.splitlines() if line.startswith("T64IRQ,CHAIN,"))
    chain_fields = dict(part.split("=",1) for part in chain.split(",")[2:])
    assert chain_fields == {"transfers":"2", "crc":fields["expert_crc"], "ok":"1"}
    trained = {}
    for line in text.splitlines():
        if line.startswith("T64IRQ,TRAINED,"):
            item = dict(part.split("=",1) for part in line.split(",")[2:])
            record, matrix = int(item["record"]), int(item["matrix"])
            key=(record,matrix)
            assert record in (0,1) and matrix in range((7,3)[record])
            groups=11 if key==(0,6) else 10 if key==(1,2) else 8
            assert item["rows"]=="128" and int(item["groups"])==groups and item["errors"]=="0"
            assert item["slots"]=="3" and item["reuses"]=="1"
            assert key not in trained
            trained[key] = item["crc"]
    assert len(trained)==10
    ring = [dict(part.split('=',1) for part in line.split(',')[2:])
            for line in text.splitlines() if line.startswith('T64IRQ,RING,')]
    assert len(ring)==20
    offset=0x200000
    for i, item in enumerate(ring):
        size=int(item['bytes'])
        record=rom[offset:offset+size]
        assert len(record)==size and record[:8]==b'T64REC01' and size%64==0
        for key in ('pi_start','pi_end','consumer_start','consumer_end'):
            item[key]=int(item[key])
        assert (item['pi_end']-item['pi_start'])&0xffffffff
        assert (item['consumer_end']-item['consumer_start'])&0xffffffff
        assert ((item['consumer_start']-item['pi_end'])&0xffffffff)<0x80000000
        check_visits(item)
        assert {k:v for k,v in item.items() if k not in ('pi_start','pi_end','consumer_start','consumer_end','output_crc','output_crc_visit1')}=={
            'index':str(i), 'slot':str(i%3), 'record':str(i%2),
            'visits':'2',
            'matrices':str((7,3)[i%2]), 'rows':str((3200,1792)[i%2]), 'bytes':str(size),
            'crc':f'{zlib.crc32(record):08x}', 'ok':'1'}
        offset+=size
    assert offset==len(rom)
    rows=[]
    for line in text.splitlines():
        if line.startswith('T64IRQ,SAMPLE,'):
            entry=dict(part.split('=',1) for part in line.split(',')[2:])
            for key in ('fixture','record','matrix','chunk','mode','trial','tiles','groups','errors','transfers'): entry[key]=int(entry[key])
            assert entry['errors']==0
            assert entry['record']==(entry['fixture']==1) and entry['matrix']==(6 if entry['fixture']==2 else 0) and entry['chunk']==entry['fixture']
            entry['events']=[]; rows.append(entry)
        elif line.startswith('T64IRQ,PI,'):
            assert rows
            event=dict(part.split('=',1) for part in line.split(',')[2:])
            rows[-1]['events'].append({k:int(v) for k,v in event.items()})
    assert len(rows)==144
    for row in rows:
        events=row['events']; assert len(events)==row['transfers']
        assert bool(events)==bool(row['mode'])
        for i,event in enumerate(events):
            assert event['index']==i and event['bytes']==sizes[i%2]
            assert (event['end']-event['start'])&0xffffffff
    for fixture in range(3):
        for groups in (1,2,11 if fixture==2 else 8):
          for tiles in (2,4,8,16):
            selected=[r for r in rows if r['fixture']==fixture and r['tiles']==tiles and r['groups']==groups]
            assert [r['mode'] for r in selected]==[0,1,1,0]
            assert [r['trial'] for r in selected]==[0,1,2,3]
            assert len({r['crc'] for r in selected})==1
    return ({(fixture,groups):{r['crc'] for r in rows if r['fixture']==fixture and r['groups']==groups} for fixture in range(3) for groups in (1,2,11 if fixture==2 else 8)}, trained, [r['output_crc'] for r in ring])

if __name__ == '__main__':
    assert len(sys.argv)==7, "usage: verify_logs.py log0 log1 log2 rom0 rom1 rom2"
    a,b,c=[read(sys.argv[i+1],i,sys.argv[i+4]) for i in range(3)]
    assert a==b, (a,b)
    assert all(len(x)==1 for x in c[0].values())
    print('PASS: legacy Run; mixed lossless; 3 x 144 samples; Q4/lossless CRCs equal; Q3 integer oracle; 3 x 99,840 ring visit outputs; PI CRCs and event geometry')
