import numpy as np,struct,ctypes as ct,re,hashlib,json
from pathlib import Path
K=Path(__file__).resolve().parent
DEC=K.parents[2]/'operand/work/pinned/benchmarks/n64/l1_decoder'
run=ct.CDLL(str(K/'rsp.so')).run
run.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_int,ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p]
def sim(name,args,ram,rate=0,setup=0,at=0xf00):
    d=np.zeros(4096,np.uint8)
    raw=(K/(name+'.bin')).read_bytes()
    code=np.frombuffer(raw,'u1')
    d[at:at+4*len(args)]=np.array(args,'>u4').view('u1')
    counts=np.zeros(10,np.int32)
    hist=np.zeros(2048,np.int32)
    status=run(code.ctypes.data,len(raw),d.ctypes.data,ram.ctypes.data,ram.nbytes,rate,setup,counts.ctypes.data,hist.ctypes.data)
    assert status==0,status
    return counts,hist
def capsule():
    data=(DEC/'capsule.bin').read_bytes()
    assert hashlib.sha256(data).hexdigest()==json.loads((DEC/'manifest.json').read_text())['capsule']
    h=(DEC/'model.h').read_text()
    names=re.search(r'enum \{ (M_ATTENTION_GAIN.*?) \};',h)[1].split(', ')
    desc=h.split('static const l1_tensor tensors[] = {')[1].split('};')[0]
    rows=re.findall(r'\{([\d,]+)\}',desc)
    offset=int(rows[names.index('M_CORE_0_DOWN')].split(',')[0])
    return np.frombuffer(data,'u1',count=29*128*1032,offset=offset).reshape(29,16,8,1032)
def unpack(panel):
    u=panel[...,:1024].reshape(-1,4,32,8)
    w=np.stack((u&15,u>>4),axis=-1).transpose(0,1,3,2,4).reshape(*panel.shape[:-1],32,64).astype('i8')-8
    s=panel[...,1024:].copy().view('>u2').astype('i8')
    return w,s
def gold(w,s,x):
    dot=np.einsum('sgij,gj->sgi',w,x.reshape(-1,64).astype('i8'))
    return ((dot*s.repeat(8,-1))//512).sum(1).reshape(-1)
def store(mem,off,b):
    b=np.frombuffer(b,dtype=np.uint8)
    mem[off:off+len(b)]=b
def legacy(panel,x,rate=0,setup=10):
    ram=np.zeros(1<<20,'u1')
    xx=x.reshape(8,32,2).astype('i8')
    for j,xj in enumerate(xx):
        l,r=xj.T
        store(ram,192*j,np.stack((l,(r>>4)-l),-1).astype('>i2').tobytes()+((r&15)<<12).astype('>u2').tobytes())
        neg=-int(xj.sum())
        store(ram,1536+j*4,struct.pack('>HH',(neg>>4)&65535,neg&15))
    store(ram,4096,panel.tobytes())
    out=1<<19
    stat,hist=sim('legacy',[0,4096,out,16,0,0,0,8],ram,rate,setup)
    y=ram[out:out+2048].view('>u2').astype('i8').reshape(-1,2,8)
    y=((y[:,1]<<16)|y[:,0]).astype('i4').ravel()
    ref=gold(*unpack(panel),x)
    np.testing.assert_array_equal(y,ref)
    return stat
if __name__=='__main__':
    rng=np.random.default_rng(73)
    a=capsule()
    for i in range(29):
        x=rng.integers(-8191,8192,512)
        s=legacy(a[i],x)
    print('legacy exact 29x512x512 PASS; clk ops pairs stalls polls DMA-count bytes first-hazard raw unused:',s)
    for rate in (140,320):
        print(rate,legacy(a[0],x,rate))
