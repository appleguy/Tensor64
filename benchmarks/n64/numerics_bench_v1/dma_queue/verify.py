"""Validate three-descriptor SP DMA experiment; no assumed queue behavior."""
import re
import statistics
import zlib


def verify(raw):
    lines=raw.splitlines(keepends=True)
    positions=[i for i,x in enumerate(lines) if x.startswith(b'T64QUEUE,')]
    if not positions or positions != list(range(positions[0],positions[-1]+1)):
        raise ValueError('missing/interleaved transcript')
    lines=lines[positions[0]:positions[-1]+1]
    if len(lines)!=33 or lines[0]!=b'T64QUEUE,START,reps=31\n':
        raise ValueError('wrong record count')
    end=re.fullmatch(rb'T64QUEUE,DONE,samples=31,errors=0,crc32=([0-9a-f]{8})\n',lines[-1])
    if not end or int(end.group(1),16)!=zlib.crc32(b''.join(lines[:-1])):
        raise ValueError('CRC or guest failure')
    pattern=re.compile(rb'T64QUEUE,SAMPLE,rep=(\d+),t0=(\d+),t1=(\d+),t2=(\d+),t3=(\d+),t4=(\d+),t5=(\d+),busy1=([01]),full1=([01]),busy2=([01]),full2=([01]),polls=(\d+),ok=1\n')
    samples=[]
    for rep,line in enumerate(lines[1:-1]):
        m=pattern.fullmatch(line)
        if not m: raise ValueError('malformed sample')
        row=list(map(int,m.groups()))
        if row[0]!=rep or any(x>0xffffffff for x in row) or row[-1]>=100000:
            raise ValueError('invalid sample')
        ticks=row[1:7]; deltas=[(ticks[i+1]-ticks[i])&0xffffffff for i in range(5)]
        if any(x>=0x40000000 for x in deltas): raise ValueError('invalid counter')
        samples.append({'issue1':deltas[0], 'issue2_with_status':deltas[1],
                        'full_poll':deltas[3], 'third_and_drain':deltas[4],
                        'busy1':row[7],'full1':row[8], 'busy2':row[9], 'full2':row[10], 'polls':row[11]})
    return {'samples':samples,'full_after_second':sum(x['full2'] for x in samples),
            'median_full_poll_count':statistics.median(x['full_poll'] for x in samples)}
