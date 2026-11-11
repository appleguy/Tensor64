"""Verify RSP length-sweep transcript, halt state and fixture arithmetic."""
import re
import zlib
from cases import cases
from images import image
from oracle import execute


def fixture():
    data = bytearray(4096)
    for i in range(128):
        value = 0 if i >= 124 else (((i*109+17)&65535)<<16) | ((i*43+23)&65535)
        data[4*i:4*i+4] = value.to_bytes(4, 'big')
    return data


def expected(case, role):
    body = case.body if role == 0 else case.control
    if case.name.startswith('vmudh'):
        memory = execute(image(body), fixture()).dmem
        return (memory[0x400:0x480] + memory[0x500:0x530]).hex()
    memory = fixture()
    vectors = [[int.from_bytes(memory[16*r+2*l:16*r+2*l+2], 'big') for l in range(8)] for r in range(32)]
    acc = [0]*8
    dependent = case.name.endswith('dependent')
    for i in range(len(body)):
        vd, vs = (4, 4) if dependent else (4+i%8, 1)
        for lane in range(8):
            b = vectors[2][lane]; b = b-65536 if b & 32768 else b
            acc[lane] = (acc[lane]+vectors[vs][lane]*b) & ((1<<48)-1)
            value = acc[lane]-(1<<48) if acc[lane]&(1<<47) else acc[lane]
            vectors[vd][lane] = 0 if value < -(1<<31) else 65535 if value >= (1<<31) else value&65535
    output = b''.join(x.to_bytes(2,'big') for row in vectors[4:12] for x in row)
    output += b''.join(((x>>shift)&65535).to_bytes(2,'big') for shift in (32,16,0) for x in acc)
    return output.hex()


def verify(raw):
    lines=raw.splitlines(keepends=True)
    pos=[i for i,line in enumerate(lines) if line.startswith(b'T64VU,')]
    if not pos or pos != list(range(pos[0],pos[-1]+1)):
        raise ValueError('missing or interleaved records')
    lines=lines[pos[0]:pos[-1]+1]; cs=cases(); total=len(cs)*14
    if len(lines)!=total+2 or lines[0]!=f'T64VU,START,cases={len(cs)},reps=7,words=128_256,oracle=repeat\n'.encode():
        raise ValueError('bad header or count')
    end=re.fullmatch(rb'T64VU,DONE,rows=(\d+),errors=0,crc32=([0-9a-f]{8})\n',lines[-1])
    if not end or int(end[1])!=total or int(end[2],16)!=zlib.crc32(b''.join(lines[:-1])):
        raise ValueError('bad CRC or guest error')
    pattern=re.compile(rb'T64VU,SAMPLE,rep=(\d+),id=(\d+),name=([a-z0-9_]+),role=([01]),start=(\d+),end=(\d+),status=([0-9a-f]+),pc=([0-9a-f]+),out=([0-9a-f]{352})\n')
    oracle={(i,role):expected(c,role) for i,c in enumerate(cs) for role in range(2)}
    data={}
    for seq,line in enumerate(lines[1:-1]):
        m=pattern.fullmatch(line)
        if not m: raise ValueError('malformed sample')
        rep,ident,name,role,lower,upper,status,pc,output=m.groups()
        rep,ident,role,lower,upper=map(int,(rep,ident,role,lower,upper))
        if (rep,ident,role)!=(seq//(2*len(cs)), (seq//2)%len(cs), seq%2) or name.decode()!=cs[ident].name:
            raise ValueError('incorrect order')
        if lower>=8192 or not 0<upper<8192 or int(status,16)&3!=3 or int(pc,16)!=(0x538 if role else 0x338):
            raise ValueError('invalid bound or halt')
        if output.decode()!=oracle[(ident,role)]: raise ValueError('fixture arithmetic mismatch')
        data.setdefault(cs[ident].name,{}).setdefault(str(role),[]).append([lower,upper])
    return {'samples':total,'bounds':data,'oracle':'existing RSP interpreter and fixture-specific model; not independent conformance'}
