"""Validate guest clock samples; external host timestamps are separate."""
import re,zlib


def verify(raw):
    lines=raw.splitlines(keepends=True);idx=[i for i,x in enumerate(lines) if x.startswith(b'T64CLOCK,')]
    if not idx or idx!=list(range(idx[0],idx[-1]+1)):raise ValueError('missing or interleaved transcript')
    lines=lines[idx[0]:idx[-1]+1]
    if len(lines)!=23 or not re.fullmatch(rb'T64CLOCK,START,samples=21,prid=[0-9a-f]{8}\n',lines[0]):raise ValueError('bad start/length')
    done=re.fullmatch(rb'T64CLOCK,DONE,rows=21,crc32=([0-9a-f]{8})\n',lines[-1])
    if not done or int(done[1],16)!=zlib.crc32(b''.join(lines[:-1])):raise ValueError('bad CRC')
    counts=[]
    for i,line in enumerate(lines[1:-1]):
        m=re.fullmatch(rb'T64CLOCK,SAMPLE,seq=(\d+),count=(\d+)\n',line)
        if not m or int(m[1])!=i or int(m[2])>0xffffffff:raise ValueError('bad sample')
        c=int(m[2]);
        if counts and not 0<((c-counts[-1])&0xffffffff)<0x40000000:raise ValueError('bad interval')
        counts.append(c)
    return counts
