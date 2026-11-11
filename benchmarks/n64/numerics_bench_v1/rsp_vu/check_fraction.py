"""Fixture-specific VMULU / VMACF / VMACU output model; no timing claims."""
import argparse
from pathlib import Path
from check_function import fixture
from verify import verify

OPS=('vmulu','vmacf','vmacu')
MASK=(1<<48)-1


def model(op, dependent):
    if op not in OPS: raise ValueError('unsupported opcode')
    mem=fixture()
    v=[[int.from_bytes(mem[r*16+2*l:r*16+2*l+2],'big') for l in range(8)] for r in range(32)]
    acc=[0]*8
    def signed(n): return n-65536 if n&32768 else n
    for i in range(128):
        vd=4 if dependent else 4+i%8
        vs=4 if dependent else 1
        for lane in range(8):
            product=2*signed(v[vs][lane])*signed(v[2][lane])
            acc[lane]=((product+0x8000) if op=='vmulu' else (acc[lane]+product))&MASK
            a=acc[lane]-(1<<48) if acc[lane]&(1<<47) else acc[lane]
            if op=='vmacf': val=max(-32768,min(32767,a>>16))&65535
            else: val=0 if a<0 else 65535 if a>=0x80000000 else (a>>16)&65535
            v[vd][lane]=val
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
            if f[b'out'].decode()!=expected[name]: raise ValueError('fractional mismatch: '+name)
            count+=1
    if count!=42: raise ValueError('missing fractional samples')
    return count


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('raw',type=Path)
    print('fractional rows checked:',check(p.parse_args().raw.read_bytes()))
