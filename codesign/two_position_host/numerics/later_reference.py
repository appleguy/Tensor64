"""Independent scalar float32 and integer reconstruction of C GQA attention."""
import numpy as np
f=np.float32

def expf(x):
    x=f(x)
    if x < f(-86): return f(0)
    if x > f(87): x=f(87)
    y=f(x*f(float.fromhex('0x1.715476p+0'))); n=int(np.rint(y))
    r=f(f(y-f(n))*f(float.fromhex('0x1.62e43p-1')))
    p=f(float.fromhex('0x1.a01a02p-13'))
    for c in ('0x1.6c16c2p-10','0x1.111112p-7','0x1.555556p-5','0x1.555556p-3','0x1.0p-1','0x1.0p+0','0x1.0p+0'):
        p=f(f(p*r)+f(float.fromhex(c)))
    bits=np.array([(n+127)<<23],dtype=np.uint32).view(np.float32)[0]
    return f(p*bits)

def reconstruct(q,kc,ks,vc,vs):
    q=np.asarray(q,dtype=np.float32);kc=np.asarray(kc,dtype=np.int8);ks=np.asarray(ks,dtype=np.float32);vc=np.asarray(vc,dtype=np.int8);vs=np.asarray(vs,dtype=np.float32)
    if q.shape!=(8,64) or kc.ndim!=3 or kc.shape[0]!=2 or kc.shape[2]!=64 or vc.shape!=kc.shape or ks.shape!=kc.shape[:2] or vs.shape!=ks.shape or not all(np.isfinite(a).all() for a in (q,ks,vs)) or np.any(ks<=0) or np.any(vs<=0): raise ValueError('invalid attention inputs')
    n=kc.shape[1]
    if not 1<=n<=256: raise ValueError('invalid history')
    qscale=np.maximum(np.max(np.abs(q),axis=1),f(1e-8))/f(8191)
    qc=np.clip(np.rint(q/qscale[:,None]),-8191,8191).astype(np.int16)
    dots=np.empty((8,n),np.int32);scores=np.empty((8,n),np.float32);exps=np.empty_like(scores);prob=np.empty_like(scores);weighted=np.empty_like(scores);wc=np.empty((8,n),np.int16);ws=np.empty(8,np.float32);vd=np.empty((8,64),np.int32);out=np.empty((8,64),np.float32)
    for h in range(8):
        dots[h]=kc[h//4].astype(np.int32)@qc[h].astype(np.int32)
        scores[h]=((dots[h].astype(np.float32)*qscale[h])*ks[h//4])*f(.125)
        mx=np.max(scores[h]); total=f(0)
        for t in range(n):
            exps[h,t]=expf(f(scores[h,t]-mx));total=f(total+exps[h,t])
        prob[h]=exps[h]/total; weighted[h]=prob[h]*vs[h//4]
        ws[h]=max(f(np.max(weighted[h])/f(32767)),f(1e-12))
        wc[h]=np.clip(np.rint(weighted[h]/ws[h]),0,32767).astype(np.int16)
        vd[h]=wc[h].astype(np.int32)@vc[h//4].astype(np.int32)
        out[h]=vd[h].astype(np.float32)*ws[h]
    return dict(qcodes=qc,qscale=qscale,kdots=dots,scores=scores,exps=exps,prob=prob,weighted=weighted,wcodes=wc,wscale=ws,vdots=vd,a=out)
