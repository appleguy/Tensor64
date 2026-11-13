#!/usr/bin/env python3
import ctypes as C, math, os, pathlib, random, struct, subprocess, tempfile
from fractions import Fraction
P = pathlib.Path(__file__).resolve().parent
R = P.parents[2]
subprocess.run(['python3', str(P/'verify_sources.py')], check=True)
scratch = '/Volumes/NVM/AI_Agent_Runtime/tmp'
os.makedirs(scratch, exist_ok=True)
with tempfile.TemporaryDirectory(dir=scratch, prefix='float-setup-') as d:
    lib = pathlib.Path(d)/'probe.dylib'
    subprocess.run(['cc','-std=c11','-O2','-fno-fast-math','-ffp-contract=off','-dynamiclib',str(P/'probe.c'),'-o',str(lib)],check=True)
    x=C.CDLL(str(lib)); u=C.c_uint32; f=C.c_float; i=C.c_int32
    x.probe_scale.argtypes=[f,C.POINTER(u)]; x.probe_scale.restype=C.c_bool
    for name in ('probe_float','probe_fixed'):
        fun=getattr(x,name); fun.argtypes=[C.POINTER(i),u,f,C.POINTER(f)]; fun.restype=C.c_bool
    x.probe_admitted.restype=C.c_bool
    assert not x.probe_admitted()
    f32=lambda v: struct.unpack('f',struct.pack('f',v))[0]
    scales=[0.,-0.,-1.,1.,float('nan'),float('inf'),-float('inf'),2**-32,3*2**-32,5*2**-32,2**-150,2**-149,2**-31,0.001,0.5, f32(1-2**-24)]
    random.seed(41)
    scales += [struct.unpack('f',struct.pack('I',random.getrandbits(32)))[0] for _ in range(3000)]
    for s in scales:
        s=f32(s); q=u(99); ok=x.probe_scale(s,C.byref(q))
        expected=round(Fraction.from_float(s)*2**31) if math.isfinite(s) and 0<=s<1 else None
        valid=expected is not None and expected<=0x7fffffff
        assert ok==valid, (s,expected,ok)
        assert q.value==(expected if valid else 99)
    assert not x.probe_scale(f(0.5),None)
    ds=[0,1,-1,2,-2,63,-63,2**24+1,-2**24-1,2**31-1,-2**31]
    ds += [random.randint(-2**31,2**31-1) for _ in range(1000)]
    for n in (1,8,32,64,128,1024,8192,16384):
        dots=(i*n)(*(ds[j%len(ds)] for j in range(n))); a=(f*n)(); b=(f*n)()
        for s in (0.,2**-32,3*2**-32,0.0001,0.5):
            s=f32(s); q=round(Fraction.from_float(s)*2**31)
            assert x.probe_float(dots,n,s,a)
            expected=[]
            for dot in dots:
                product=dot*q; mag=(abs(product)+(1<<20))>>21
                val=-mag if product<0 else mag
                if not -(2**31)<=val<2**31: break
                expected.append(val)
            ok=x.probe_fixed(dots,n,s,b)
            assert ok==(len(expected)==n), (n,s)
            for j,val in enumerate(expected):
                assert b[j]==f32(f32(val)/65536), (n,s,j,val,b[j])
                assert a[j]==f32(f32(dots[j])*f32(s/64)), (n,s,j)
                # Real error bound plus float32 conversion of Q16 and baseline.
                exact=Fraction(dots[j])*Fraction.from_float(s)/64
                bound=Fraction(abs(dots[j]),2**38)+Fraction(1,2**17)
                assert abs(Fraction(val,65536)-exact)<=bound
    ties=(i*4)(1,-1,3,-3); tieout=(f*4)()
    assert x.probe_fixed(ties,4,2**-11,tieout)
    assert list(tieout)==[2**-16,-2**-16,2**-15,-2**-15]
    special=(i*1)(1); specialout=(f*1)()
    assert x.probe_float(special,1,float('nan'),specialout) and math.isnan(specialout[0])
    assert not x.probe_fixed(special,1,float('nan'),specialout)
    dots=(i*2)(1,2**31-1); out=(f*2)(-7,-7)
    assert not x.probe_fixed(dots,2,0.5,out) and out[1]==-7
    assert not x.probe_fixed(dots,0,0.5,out)
    assert not x.probe_fixed(dots,16385,0.5,out)
    assert not x.probe_float(None,1,0.5,out)
print('HOST: adversarial scale, overflow, ties, real-error bound and lengths PASS; admission false')
