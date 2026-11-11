"""Validate PI-alone and PI+SP contention records; Count is uncalibrated."""
import re
import statistics
import zlib


def verify(raw):
    lines=raw.splitlines(keepends=True)
    pos=[i for i,x in enumerate(lines) if x.startswith(b'T64CONTEND,')]
    if not pos or pos!=list(range(pos[0],pos[-1]+1)): raise ValueError('missing/interleaved transcript')
    lines=lines[pos[0]:pos[-1]+1]
    if len(lines)!=23 or lines[0]!=b'T64CONTEND,START,reps=7,pi_bytes=65536,sp_bytes=4096\n': raise ValueError('wrong records')
    end=re.fullmatch(rb'T64CONTEND,DONE,samples=21,errors=0,crc32=([0-9a-f]{8})\n',lines[-1])
    if not end or int(end.group(1),16)!=zlib.crc32(b''.join(lines[:-1])): raise ValueError('CRC or guest failure')
    pat=re.compile(rb'T64CONTEND,SAMPLE,seq=(\d+),rep=(\d+),mode=([012]),p0=(\d+),p1=(\d+),s0=(\d+),s1=(\d+),transfers=(\d+),busy=1,ok=1\n')
    rows=[]
    for seq,line in enumerate(lines[1:-1]):
        m=pat.fullmatch(line)
        if not m: raise ValueError('malformed sample')
        ix,rep,mode,p0,p1,s0,s1,transfers=map(int,m.groups())
        if (ix,rep,mode)!=(seq,seq//3,seq%3) or any(v>0xffffffff for v in (p0,p1,s0,s1)):
            raise ValueError('invalid sequence/counter')
        pi=(p1-p0)&0xffffffff; sp=(s1-s0)&0xffffffff
        if not 0<pi<0x40000000 or (mode==0 and (s0 or s1 or transfers)) or (mode and (not 0<sp<0x40000000 or not 0<transfers<10000)):
            raise ValueError('invalid interval/transfer count')
        if mode and ((s0-p0)&0xffffffff) + sp > pi:
            raise ValueError('SP interval outside PI observation')
        rows.append({'rep':rep,'mode':mode,'pi_observed_count':pi,'sp_count':sp,'sp_transfers':transfers})
    return {'samples':rows,'pi_median_count_by_mode':{str(mode):statistics.median(r['pi_observed_count'] for r in rows if r['mode']==mode) for mode in range(3)}}
