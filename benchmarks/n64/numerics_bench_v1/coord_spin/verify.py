"""Verify bounded Count-spin handshakes and transcript integrity."""
import re
import zlib


def verify(raw):
    lines=raw.splitlines(keepends=True)
    positions=[i for i,line in enumerate(lines) if line.startswith(b'T64HAND,')]
    if not positions or positions!=list(range(positions[0],positions[-1]+1)):
        raise ValueError('missing or interleaved transcript')
    lines=lines[positions[0]:positions[-1]+1]
    if len(lines)!=35 or lines[0]!=b'T64HAND,START,modes=3,reps=11\n':
        raise ValueError('wrong header or sample count')
    done=re.fullmatch(rb'T64HAND,DONE,rows=33,errors=0,crc32=([0-9a-f]{8})\n',lines[-1])
    if not done or int(done[1],16)!=zlib.crc32(b''.join(lines[:-1])):
        raise ValueError('CRC or guest failure')
    out={name:[] for name in ('status','semaphore','mailbox')}
    for i,line in enumerate(lines[1:-1]):
        m=re.fullmatch(rb'T64HAND,SAMPLE,mode=(\d+),rep=(\d+),lo=(\d+),hi=(\d+),ok=1\n',line)
        if not m: raise ValueError('malformed sample')
        mode,rep,low,high=map(int,m.groups())
        if (mode,rep)!=(i//11,i%11) or low>=4096 or not 0<high<4096:
            raise ValueError('wrong order or bounds')
        out[('status','semaphore','mailbox')[mode]].append([low,high])
    return {'bounds':out,'samples':33}
