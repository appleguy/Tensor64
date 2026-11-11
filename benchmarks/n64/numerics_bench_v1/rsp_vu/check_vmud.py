"""Fixture-specific VMUDL/M/N output model; no clock or conformance claim."""
import argparse
from pathlib import Path
from check_function import fixture
from verify import verify

OPS=('vmudl','vmudm','vmudn')
MASK=(1<<48)-1


def model(op,dependent):
    if op not in OPS: raise ValueError('unsupported opcode')
    mem=fixture()
    v=[[int.from_bytes(mem[r*16+2*l:r*16+2*l+2],'big') for l in range(8)] for r in range(32)]
    acc=[0]*8
    def signed(n): return n-65536 if n&32768 else n
    for i in range(128):
        vd=4 if dependent else 4+i%8
        vs=4 if dependent else 1
        for lane in range(8):
            a,b=v[vs][lane],v[2][lane]
            if op=='vmudl': acc[lane]=((a*b)>>16)&MASK; result=acc[lane]
            elif op=='vmudm': acc[lane]=(signed(a)*b)&MASK; result=acc[lane]>>16
            else: acc[lane]=(a*signed(b))&MASK; result=acc[lane]
            v[vd][lane]=result&65535
    out=b''.join(x.to_bytes(2,'big') for row in v[4:12] for x in row)
    out+=b''.join(((x>>shift)&65535).to_bytes(2,'big') for shift in (32,16,0) for x in acc)
    return out.hex()


def check(raw):
    verify(raw)
    expected={f'{op}_e0_{"dependent" if dep else "stream"}':model(op,dep) for op in OPS for dep in (False,True)}
    count=0
    for line in raw.splitlines():
        if not line.startswith(b'T64VU,SAMPLE,'): continue
        f=dict(x.split(b'=',1) for x in line.split(b',')[2:]); name=f[b'name'].decode()
        if name in expected and f[b'role']==b'0':
            if f[b'out'].decode()!=expected[name]: raise ValueError('VMUD mismatch: '+name)
            count+=1
    if count!=42: raise ValueError('missing VMUD samples')
    return count


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('raw',type=Path)
    print('VMUD rows checked:',check(p.parse_args().raw.read_bytes()))
