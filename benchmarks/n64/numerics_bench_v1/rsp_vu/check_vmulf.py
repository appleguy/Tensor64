"""Fixture-specific VMULF functional model; does not model VU timing."""
import argparse
from pathlib import Path
from check_function import fixture
from verify import verify


def model(dependent):
    memory=fixture()
    regs=[[int.from_bytes(memory[r*16+l*2:r*16+l*2+2], 'big') for l in range(8)] for r in range(32)]
    acc=[0]*8
    def signed(x): return x-65536 if x&32768 else x
    for i in range(128):
        vd=4 if dependent else 4+i%8
        vs=4 if dependent else 1
        for lane in range(8):
            acc[lane]=(signed(regs[vs][lane])*signed(regs[2][lane])*2+0x8000)&((1<<48)-1)
            n=acc[lane]-(1<<48) if acc[lane]&(1<<47) else acc[lane]
            regs[vd][lane]=max(-32768,min(32767,n>>16))&65535
    out=b''.join(x.to_bytes(2,'big') for row in regs[4:12] for x in row)
    out+=b''.join(((x>>shift)&65535).to_bytes(2,'big') for shift in (32,16,0) for x in acc)
    return out.hex()


def check(raw):
    verify(raw)
    expected={'vmulf_e0_stream': model(False),'vmulf_e0_dependent':model(True)}
    count=0
    for line in raw.splitlines():
        if not line.startswith(b'T64VU,SAMPLE,'): continue
        f=dict(x.split(b'=',1) for x in line.split(b',')[2:])
        name=f[b'name'].decode()
        if name in expected and f[b'role']==b'0':
            if f[b'out'].decode()!=expected[name]: raise ValueError('VMULF mismatch: '+name)
            count+=1
    if count!=14: raise ValueError('missing VMULF samples')
    return count


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('raw',type=Path)
    print('VMULF rows checked:',check(p.parse_args().raw.read_bytes()))
