"""Validate DMA curve; idle-adjusted values are not isolated DMA service.

The idle control lacks the DMA register write and may affect placement.
"""
import re
import statistics
import zlib


def verify(raw):
    lines=raw.splitlines(keepends=True)
    positions=[i for i,x in enumerate(lines) if x.startswith(b'T64DMA,')]
    if not positions or positions != list(range(positions[0],positions[-1]+1)):
        raise ValueError('missing/interleaved transcript')
    lines=lines[positions[0]:positions[-1]+1]
    if len(lines)!=182 or lines[0]!=b'T64DMA,START,reps=9,sizes=10\n':
        raise ValueError('wrong size or header')
    end=re.fullmatch(rb'T64DMA,DONE,samples=180,errors=0,crc32=([0-9a-f]{8})\n',lines[-1])
    if not end or int(end.group(1),16)!=zlib.crc32(b''.join(lines[:-1])):
        raise ValueError('CRC or guest failure')
    pattern=re.compile(rb'T64DMA,SAMPLE,seq=(\d+),rep=(\d+),size=(\d+),dir=([01]),start=(\d+),end=(\d+)(?:,base_start=(\d+),base_end=(\d+))?,ok=1\n')
    values={}
    has_baseline=None
    for seq,line in enumerate(lines[1:-1]):
        m=pattern.fullmatch(line)
        if not m: raise ValueError('malformed sample')
        ix,rep,size,direction,start,end=map(int,m.groups()[:6])
        baseline=m.groups()[6:]
        present = baseline[0] is not None
        if has_baseline is None: has_baseline = present
        elif present != has_baseline: raise ValueError('inconsistent baseline fields')
        if baseline[0] is not None:
            bs,be=map(int,baseline)
            if bs>0xffffffff or be>0xffffffff or not 0<((be-bs)&0xffffffff)<0x40000000:
                raise ValueError('invalid baseline counter')
        if (ix,rep,size,direction)!=(seq,seq//20,8<<((seq%20)//2),seq%2) or start>0xffffffff or end>0xffffffff:
            raise ValueError('incorrect sample/order')
        delta=(end-start)&0xffffffff
        if not 0<delta<0x40000000: raise ValueError('invalid counter')
        values.setdefault((size,direction),[]).append((delta, None if baseline[0] is None else ((be-bs)&0xffffffff)))
    return [{'size':size,'direction':'from_dmem' if direction else 'to_dmem',
             'median_count':statistics.median(x for x,_ in v),'min_count':min(x for x,_ in v),'max_count':max(x for x,_ in v),
             'samples':[x for x,_ in v], 'baseline_samples':[b for _,b in v] if has_baseline else None,
             'baseline_median_count':statistics.median(b for _,b in v) if has_baseline else None,
             'paired_idle_adjusted_median_count':statistics.median(x-b for x,b in v) if has_baseline else None}
            for (size,direction),v in sorted(values.items())]
