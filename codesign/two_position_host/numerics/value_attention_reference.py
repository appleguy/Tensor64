"""Independent first-position KV and grouped-query attention reconstruction."""
import numpy as np

def singleton(value):
    value=np.asarray(value,dtype=np.float32)
    if value.shape!=(128,) or not np.isfinite(value).all(): raise ValueError('expected two finite 64-element value heads')
    v=value.reshape(2,64)
    peak=np.maximum(np.max(np.abs(v),axis=1),np.float32(1e-8))
    vs=(peak/np.float32(127)).astype(np.float32)
    inverse=(np.float32(1)/vs).astype(np.float32)
    vc=np.clip(np.rint(v*inverse[:,None]),-127,127).astype(np.int8)
    headscale=np.repeat(vs,4)
    ws=np.maximum(headscale/np.float32(32767),np.float32(1e-12)).astype(np.float32)
    wc=np.clip(np.rint(headscale/ws),0,32767).astype(np.int16)
    dots=np.repeat(vc.astype(np.int32),4,axis=0)*wc.astype(np.int32)[:,None]
    a=(dots.astype(np.float32)*ws[:,None]).astype(np.float32)
    return vc.ravel(),vs,wc,ws,dots.ravel(),a.ravel()
