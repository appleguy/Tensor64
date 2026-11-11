"""Check chase CRC, ordering, completed ring and modular Count intervals."""
import re
import statistics
import zlib


def first_random():
    p=list(range(1024));s=0x72a54c19
    for i in range(1023,0,-1):
        s ^= s<<13 & 0xffffffff; s ^= s>>17; s ^= s<<5 & 0xffffffff; s &= 0xffffffff
        j=s%(i+1);p[i],p[j]=p[j],p[i]
    return p[0]


def verify(raw):
    lines=raw.splitlines(keepends=True);idx=[i for i,x in enumerate(lines) if x.startswith(b'T64STRIDE,')]
    if not idx or idx!=list(range(idx[0],idx[-1]+1)):raise ValueError('missing or interleaved transcript')
    lines=lines[idx[0]:idx[-1]+1]
    if len(lines)!=58 or lines[0]!=b'T64STRIDE,START,reps=7,nodes=1024,strides=64:4\n':raise ValueError('wrong records')
    end=re.fullmatch(rb'T64STRIDE,DONE,rows=56,errors=0,crc32=([0-9a-f]{8})\n',lines[-1])
    if not end or int(end[1],16)!=zlib.crc32(b''.join(lines[:-1])):raise ValueError('CRC or guest error')
    pat=re.compile(rb'T64STRIDE,SAMPLE,seq=(\d+),rep=(\d+),mode=([0-7]),start=(\d+),end=(\d+),first=(\d+),last=(\d+),ok=1\n')
    rows=[]
    for seq,line in enumerate(lines[1:-1]):
        m=pat.fullmatch(line)
        if not m:raise ValueError('malformed sample')
        ix,rep,mode,start,end,first,last=map(int,m.groups())
        ticks=(end-start)&0xffffffff
        if (ix,rep,mode)!=(seq,seq//8,seq%8) or start>0xffffffff or end>0xffffffff or not 0<ticks<0x40000000 or first!=(first_random() if mode&1 else 0) or last!=first:raise ValueError('invalid sample')
        rows.append({'rep':rep,'mode':mode,'count':ticks})
    return {'samples':rows,'median_count_by_mode':{str(mode):statistics.median(r['count'] for r in rows if r['mode']==mode) for mode in range(8)}}
