from check import *
def pack(w,s):
    z=(w+8).astype('u1').reshape(-1,2,16,64)
    codes=(z[:,:,:8,:]|(z[:,:,8:,:]<<4)).transpose(0,1,3,2).copy().reshape(-1,1024)
    return np.concatenate([codes,s.astype('>u2').reshape(-1,4).view('u1')],axis=-1)
def wide(y):
    return np.stack([(y.reshape(-1,32)>>j)&65535 for j in (0,16,32)],axis=1).astype('>u2').tobytes()
def calc(name,w,s,x,mode=0,prev=None,rate=0,setup=10,check=True):
    rows,g=w.shape[:2]
    mem=np.full(1<<20,0x57,'u1')
    out=1<<19
    store(mem,0,x.astype('>i2').tobytes())
    if mode:
        assert g==2
        for j in range(2):store(mem,4096+(j<<17),pack(w[:,j:j+1],s[:,j:j+1]).tobytes())
    else:store(mem,4096,pack(w,s).tobytes())
    if mode==2:store(mem,out,wide(prev))
    stat,hist=sim(name,[0,4096,4096+(1<<17),out,rows,g,mode],mem,rate,setup if rate else 0,4000)
    y=mem[out:out+192*rows].view('>u2').astype('i8').reshape(rows,3,32)
    val=(y[:,0]+(y[:,1]<<16)+(y[:,2]<<32)).reshape(-1)
    val=((val+2**47)%2**48)-2**47
    if check:
        oracle=gold(w,s,x)+(prev if mode==2 else 0)
        if not np.array_equal(oracle,val):
            i=np.where(oracle!=val)[0][0]
            raise AssertionError((name,mode,rate,'lane',i,'expected',oracle[i],'got',val[i],val[:10],oracle[:10]))
        assert (mem[out-8:out]==0x57).all() and (mem[out+192*rows:out+192*rows+8]==0x57).all()
    return stat,hist,val
if __name__=='__main__':
    rng=np.random.default_rng(73)
    a=capsule()
    for name in ('n8','n16','n32','n64'):
        for j in range(29):
            w,s=unpack(a[j])
            x=rng.integers(-8191,8192,512)
            stats,hist,y=calc(name,w,s,x)
        print(name,'legacy',stats)
        for case in range(120):
            w=rng.integers(-8,8,(16,2,32,64))
            x=rng.integers(-8191,8192,128)
            s=rng.integers(1,65535,(16,2,4))
            if case<12:
                x[:]=(-8191,8191,0)[case%3]
                w[:]=(-8,7)[(case//3)%2]
                s[:]=65534 if case<6 else 1
            prev=rng.integers(-2**38,2**38,512)
            stats,_,y=calc(name,w,s,x,1+case%2,prev,(0,140,320)[case%3])
        print(name,'random/extreme paired D PASS',stats)
