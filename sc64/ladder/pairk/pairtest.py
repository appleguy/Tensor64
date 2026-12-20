from newcheck import *
def mf(a,b):return np.clip((a*b+16384)//32768,-32768,32767)
def testpair(name,seed=0,rate=0,setup=0,prior=True,real=None):
    rng=np.random.default_rng(seed)
    mem=np.full(1<<20,0x34,'u1')
    if real is not None: pool=real.reshape(-1,1032)
    def draw(r,g):
        if real is not None:
            return unpack(pool[rng.integers(0,len(pool),size=(r,g))])
        return rng.integers(-8,8,(r,g,32,64)),rng.integers(1,5000,(r,g,4))
    x,y=rng.integers(-8191,8192,(2,512))
    us=gold(*draw(1,8),y)
    mix=rng.integers(1000,32768,2)
    prev=rng.integers(-2**36,2**36,512) if prior else np.zeros(512,dtype='i8')
    ref=prev.copy()
    li=np.arange(-128,128)/16.
    lut=np.rint(4096*li/(1+np.exp(-li))).astype('i8')
    gate_shift=15;up_shift=9
    store(mem,0,x.astype('>i2').tobytes())
    store(mem,1024,y.astype('>i2').tobytes())
    store(mem,2048,wide(us))
    store(mem,2304,lut.astype('>i2').tobytes())
    out=1<<18
    store(mem,out,wide(prev))
    h=[]
    for j,addr in enumerate((4096,65536)):
        G,U,D=draw(2,8),draw(1,8),draw(16,1)
        store(mem,addr,b''.join(pack(*w).tobytes() for w in (G,U,D)))
        gate=gold(*G,x)
        content=np.r_[gold(*U,y),us]
        assert max(abs(gate).max(),abs(content).max())<2**31
        act=lut[128+np.clip(gate>>gate_shift,-128,127)]
        hidden=mf(mf(act,np.clip(content>>up_shift,-8191,8191)),mix[j])
        h.append(hidden)
        ref+=gold(*D,hidden)
    scratch=131072
    args=[1,0,1024,4096,65536,scratch,2048,2304,out,1+int(prior),gate_shift,up_shift,*mix]
    stat,hist=sim(name,args,mem,rate,setup,4032)
    np.testing.assert_array_equal(mem[scratch+576:scratch+832].view('>i2'),np.concatenate(h))
    np.testing.assert_array_equal(mem[out:out+3072],np.frombuffer(wide(ref),'u1'))
    assert np.all(mem[out+3072:out+3080]==0x34)
    return stat,hist
if __name__=='__main__':
    raw=capsule()
    for name in ('n8','n16','n32','n64'):
        for seed in range(40):
            stats,h=testpair(name,seed,(0,320,140)[seed%3],10,bool(seed%2),real=raw if seed%4<2 else None)
        print(name,'40 fused pair cases PASS',stats)
