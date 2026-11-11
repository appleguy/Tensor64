"""Validate the pair capture against the existing host RSP interpreter."""
import re
import statistics
import zlib
from pair_cases import cases
from pair_images import pair_image
from check_function import fixture
from oracle import execute


def control_output():
    words = [(((i*109+17)&65535)<<16) | ((i*43+23)&65535) for i in range(16,48)]
    return ''.join(f'{x:08x}' for x in words) + '0'*96


def verify(raw):
    lines = raw.splitlines(keepends=True)
    pos = [i for i, line in enumerate(lines) if line.startswith(b'T64VU,')]
    if not pos or pos != list(range(pos[0], pos[-1]+1)):
        raise ValueError('missing or interleaved records')
    lines = lines[pos[0]:pos[-1]+1]
    cs = cases()
    expected = len(cs)*7*2
    if len(lines) != expected+2 or lines[0] != f'T64VU,START,cases={len(cs)},reps=7,words=128,oracle=none\n'.encode():
        raise ValueError('wrong record count or header')
    end = re.fullmatch(rb'T64VU,DONE,rows=(\d+),errors=0,crc32=([0-9a-f]{8})\n', lines[-1])
    if not end or int(end.group(1)) != expected or int(end.group(2),16) != zlib.crc32(b''.join(lines[:-1])):
        raise ValueError('CRC or guest failure')
    pattern = re.compile(rb'T64VU,SAMPLE,rep=(\d+),id=(\d+),name=([a-z0-9_]+),role=([01]),start=(\d+),end=(\d+),status=([0-9a-f]+),pc=([0-9a-f]+),out=([0-9a-f]{360})\n')
    expected_output = {}
    for i,c in enumerate(cs):
        for role,body in enumerate((c.body,c.control)):
            d=execute(pair_image(body),fixture()).dmem
            expected_output[i,role]=(d[0x400:0x480]+d[0x500:0x534]).hex()
    data = {}
    for seq,line in enumerate(lines[1:-1]):
        m = pattern.fullmatch(line)
        if not m: raise ValueError('malformed sample')
        rep, ident, name, role, start, end, status, pc, output = m.groups()
        rep, ident, role, start, end = map(int,(rep,ident,role,start,end))
        idx = seq//2
        if (rep,ident,role) != (idx//len(cs),idx%len(cs),seq%2) or name.decode()!=cs[ident].name:
            raise ValueError('wrong sample order')
        elapsed = (end-start)&0xffffffff
        if start>0xffffffff or end>0xffffffff or not 0<elapsed<=10000000 or int(status,16)&3 != 3 or int(pc,16)!=0x338:
            raise ValueError('invalid timing or halt')
        output=output.decode()
        if output != expected_output[ident,role]: raise ValueError('host arithmetic mismatch')
        key=(ident,role)
        if key in data and data[key][0] != output: raise ValueError('inconsistent output across repetitions')
        data.setdefault(key,(output,[]))[1].append(elapsed)
    return {'samples':expected,'oracle':'host RSP interpreter; not independent silicon conformance',
            'median_count_by_case':{c.name: {'case':statistics.median(data[(i,0)][1]), 'control':statistics.median(data[(i,1)][1])} for i,c in enumerate(cs)}}
