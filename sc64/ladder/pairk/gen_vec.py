# Generate console vectors for Astra's n64 fused expert-pair kernel: blob.bin (ROM region at 2 MiB, expert i at i*128 KiB) + vec.h
import sys; sys.path.insert(0,'.')
from pairtest import *
NC=8
raw=capsule()
blob=bytearray(2<<20)
hdr=[]
def arr(name,b):
    return 'static const uint8_t %s[%d] __attribute__((aligned(16))) = {%s};\n'%(name,len(b),','.join(str(v) for v in b))
body=''
clk=[]; meta=[]
for c in range(NC):
    seed=100+c; prior=bool(c%2); real=raw if c%4<2 else None
    rng=np.random.default_rng(seed)
    mem=np.full(1<<20,0x34,'u1')
    pool=real.reshape(-1,1032) if real is not None else None
    def draw(r,g):
        if real is not None: return unpack(pool[rng.integers(0,len(pool),size=(r,g))])
        return rng.integers(-8,8,(r,g,32,64)),rng.integers(1,5000,(r,g,4))
    x,y=rng.integers(-8191,8192,(2,512))
    us=gold(*draw(1,8),y)
    mix=rng.integers(1000,32768,2)
    prev=rng.integers(-2**36,2**36,512) if prior else np.zeros(512,dtype='i8')
    ref=prev.copy()
    li=np.arange(-128,128)/16.
    lut=np.rint(4096*li/(1+np.exp(-li))).astype('i8')
    store(mem,0,x.astype('>i2').tobytes()); store(mem,1024,y.astype('>i2').tobytes()); store(mem,2048,wide(us)); store(mem,2304,lut.astype('>i2').tobytes())
    out=1<<18; store(mem,out,wide(prev))
    ex=[]
    for j,addr in enumerate((4096,65536)):
        G,U,D=draw(2,8),draw(1,8),draw(16,1)
        b=b''.join(pack(*w).tobytes() for w in (G,U,D)); assert len(b)==41280
        store(mem,addr,b); ex.append(b)
        gate=gold(*G,x); content=np.r_[gold(*U,y),us]
        act=lut[128+np.clip(gate>>15,-128,127)]
        hidden=mf(mf(act,np.clip(content>>9,-8191,8191)),mix[j])
        ref+=gold(*D,hidden)
    args=[1,0,1024,4096,65536,131072,2048,2304,out,1+int(prior),15,9,*mix]
    stat,hist=sim('n64',args,mem,0,0,4032)
    assert np.array_equal(mem[out:out+3072],np.frombuffer(wide(ref),'u1'))
    for j in range(2): blob[(2*c+j)*131072:(2*c+j)*131072+41280]=ex[j]
    clk.append(int(stat[0])); meta.append((int(prior),int(mix[0]),int(mix[1])))
    body+=arr('x%d'%c,mem[0:1024].tobytes())+arr('y%d'%c,mem[1024:2048].tobytes())+arr('us%d'%c,mem[2048:2240].tobytes())+arr('lut%d'%c,mem[2304:2816].tobytes())
    body+=arr('prev%d'%c,np.frombuffer(wide(prev),'u1').tobytes())+arr('exp%d'%c,mem[out:out+3072].tobytes())
open('blob.bin','wb').write(blob)
tab='typedef struct { const uint8_t *x,*y,*us,*lut,*prev,*exp; uint32_t prior,mix0,mix1; } pcase_t;\nstatic const pcase_t cases[%d] = {\n'%NC
for c in range(NC): tab+='  {x%d,y%d,us%d,lut%d,prev%d,exp%d,%d,%d,%d},\n'%(c,c,c,c,c,c,*meta[c])
tab+='};\nstatic const uint32_t sim_clk[%d] = {%s};\n'%(NC,','.join(map(str,clk)))
open('vec.h','w').write('#include <stdint.h>\n'+body+tab)
print('sim clk per pair:',clk)
