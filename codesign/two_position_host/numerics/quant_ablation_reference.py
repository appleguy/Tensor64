"""Independent quantizers and float64 2x2x2 input-quantization experiment."""
import numpy as np

def quant_kv(x):
    x=np.asarray(x,dtype=np.float32)
    if x.shape!=(2,8,64) or not np.isfinite(x).all():raise ValueError('expected finite two-head eight-position history')
    peak=np.maximum(np.max(np.abs(x),axis=-1),np.float32(1e-8))
    scale=(peak/np.float32(127)).astype(np.float32)
    inverse=(np.float32(1)/scale).astype(np.float32)
    codes=np.clip(np.rint(x*inverse[:,:,None]),-127,127).astype(np.int8)
    return codes,scale,(codes.astype(np.float32)*scale[:,:,None]).astype(np.float32)

def quant_q(q):
    q=np.asarray(q,dtype=np.float32)
    if q.shape!=(8,64) or not np.isfinite(q).all():raise ValueError('expected finite query')
    peak=np.maximum(np.max(np.abs(q),axis=-1),np.float32(1e-8))
    scale=(peak/np.float32(8191)).astype(np.float32)
    codes=np.clip(np.rint(q/scale[:,None]),-8191,8191).astype(np.int16)
    return codes,scale,(codes.astype(np.float32)*scale[:,None]).astype(np.float32)

def factorial(q,k,v):
    qc,qs,qd=quant_q(q);kc,ks,kd=quant_kv(k);vc,vs,vd=quant_kv(v)
    variants={}; probs={}
    for mask in range(8):
        qq=np.asarray(qd if mask&1 else q,dtype=np.float64)
        kk=np.repeat(np.asarray(kd if mask&2 else k,dtype=np.float64),4,axis=0)
        vv=np.repeat(np.asarray(vd if mask&4 else v,dtype=np.float64),4,axis=0)
        scores=np.einsum('hd,htd->ht',qq,kk)*0.125
        ex=np.exp(scores-scores.max(axis=1,keepdims=True));p=ex/ex.sum(axis=1,keepdims=True)
        probs[mask]=p;variants[mask]=np.einsum('ht,htd->hd',p,vv)
    # Möbius finite differences are vector effects; never subtract scalar maxima.
    effects={}
    for mask in range(1,8):
        effect=np.zeros((8,64),np.float64)
        for sub in range(8):
            if sub & ~mask==0:effect+=(-1 if (mask.bit_count()-sub.bit_count())%2 else 1)*variants[sub]
        effects[mask]=effect
    return dict(qcodes=qc,qscale=qs,kcodes=kc,kscale=ks,vcodes=vc,vscale=vs,variants=variants,probs=probs,effects=effects)
