"""Compare the shared C sampler against an independent unbounded-integer oracle."""
import ctypes as c
import random
import subprocess
import tempfile
from pathlib import Path

HERE=Path(__file__).resolve().parent
class State(c.Structure):
    _fields_=[('vocab',c.c_uint32),('seen',c.c_uint8*2048)]

def reference(q,seen):
    def rank(i):
        v=q[i]
        return v*(130 if i not in seen else 100 if v>0 else 169)
    return max(range(len(q)),key=lambda i:(rank(i),-i))

with tempfile.TemporaryDirectory() as d:
    lib=Path(d)/'sampler.dylib'
    subprocess.run(['cc','-std=c11','-O2','-Wall','-Wextra','-Werror','-shared','-fPIC',str(HERE/'t75_sampler.c'),'-o',str(lib)],check=True)
    f=c.CDLL(str(lib)); S=c.POINTER(State); U=c.POINTER(c.c_uint); Q=c.POINTER(c.c_int32)
    f.t64_t75_init.argtypes=[S,c.c_uint];f.t64_t75_init.restype=c.c_bool
    f.t64_t75_observe.argtypes=[S,c.c_uint];f.t64_t75_observe.restype=c.c_bool
    f.t64_t75_observe_many.argtypes=[S,U,c.c_size_t];f.t64_t75_observe_many.restype=c.c_bool
    f.t64_t75_select.argtypes=[S,Q,c.c_uint,U];f.t64_t75_select.restype=c.c_bool
    rng=random.Random(20261108); s=State(); out=c.c_uint(999)
    assert not f.t64_t75_init(c.byref(s),0) and not f.t64_t75_init(c.byref(s),16385)
    assert f.t64_t75_init(c.byref(s),4)
    def check(q,seen):
        arr=(c.c_int32*len(q))(*q); snap=bytes(s)
        assert f.t64_t75_select(c.byref(s),arr,len(q),c.byref(out))
        assert out.value==reference(q,seen),(q,seen,out.value)
        assert bytes(s)==snap
    check([0,0,0,0],set()); assert out.value==0
    assert f.t64_t75_observe(c.byref(s),0); check([130,100,-1,-2],{0}); assert out.value==0
    check([-2147483648,-2147483648,-2147483648,-2147483648],{0}); assert out.value==1
    before=bytes(s); bad=(c.c_uint*2)(1,4)
    assert not f.t64_t75_observe_many(c.byref(s),bad,2) and bytes(s)==before
    assert not f.t64_t75_observe(c.byref(s),4) and bytes(s)==before
    arr=(c.c_int32*4)(1,2,3,4);out.value=999
    assert not f.t64_t75_select(c.byref(s),arr,3,c.byref(out)) and out.value==999
    for n in (1,2,7,8,9,31,256,16384):
        assert f.t64_t75_init(c.byref(s),n); seen=set()
        iterations=50 if n==16384 else 500
        for step in range(iterations):
            for _ in range(rng.randrange(5)):
                token=rng.randrange(n); seen.add(token)
                assert f.t64_t75_observe(c.byref(s),token)
            q=[rng.choice([-2147483648,2147483647,0,-1,1,rng.randint(-1000000,1000000)]) for _ in range(n)]
            check(q,seen)
            if step%31==0:
                assert f.t64_t75_init(c.byref(s),n);seen.clear()
print('PASS: Python integer oracle, 3550+ cases, 16K vocab, full seen history, extremes, ties, reset and invalid inputs')
