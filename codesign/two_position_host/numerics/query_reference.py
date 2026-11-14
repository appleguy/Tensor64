"""Independent NumPy reconstruction of the exported G3 query GEMV ABI."""
import numpy as np

def decode_query(codes,scales,rows=512,cols=512):
    if rows%8 or cols%64 or len(codes)!=rows*cols//2 or len(scales)!=(rows//8)*(cols//64)*2:
        raise ValueError('unsupported tiled geometry')
    r=np.arange(rows,dtype=np.int64)[:,None]; c=np.arange(cols,dtype=np.int64)[None,:]
    tile=(c//64)*(rows//8)+r//8
    offset=tile*256+(c%64//4)*16+(r%8)*2
    blob=np.frombuffer(codes,dtype=np.uint8)
    word=(blob[offset].astype(np.uint16)<<8)|blob[offset+1].astype(np.uint16)
    weights=((word >> (4*(c%4))) & 15).astype(np.int16)-8
    scale=np.frombuffer(scales,dtype='>u2').astype(np.int64).reshape(cols//64,rows//8).T
    if np.any(scale>32767): raise ValueError('invalid q15 scale')
    return weights,scale

def quantize(x):
    x=np.asarray(x,dtype=np.float32)
    if x.ndim!=1 or not np.isfinite(x).all() or len(x)%64: raise ValueError('invalid input')
    peak=np.maximum(np.max(np.abs(x)),np.float32(1e-8))
    scale=np.float32(peak/np.float32(8191))
    inverse=np.float32(np.float32(1)/scale)
    act=np.clip(np.rint(x*inverse),-8191,8191).astype(np.int16)
    sums=act.astype(np.int32).reshape(-1,64).sum(axis=1,dtype=np.int32)
    return act,sums,scale

def project(weights,scales,act,scale):
    if weights.ndim!=2 or weights.shape[1]!=len(act) or weights.shape[0]%8 or len(act)%64: raise ValueError('invalid geometry')
    rows,cols=weights.shape
    if scales.shape!=(rows//8,cols//64): raise ValueError('invalid scales')
    w=weights.astype(np.int64).reshape(rows,cols//64,64)
    dot=np.sum(w*act.astype(np.int64).reshape(1,cols//64,64),axis=2,dtype=np.int64)
    acc=np.sum((dot*np.repeat(scales,8,axis=0))//512,axis=1,dtype=np.int64)
    if np.any((acc < -2147483648)|(acc > 2147483647)): raise OverflowError('Q6 overflow')
    q6=acc.astype(np.int32)
    out=q6.astype(np.float32)*np.float32(scale/np.float32(64))
    return q6,out
