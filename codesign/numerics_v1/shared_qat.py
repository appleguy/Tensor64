"""CPU PyTorch references for the existing shared-C Q13/Q6/int8 KV ABI.

Strictly scoped to finite float32 CPU inputs, nearest-even host rounding and
synchronous single-token/row evaluation. Not a substitute for ROM parity.
"""
import torch
import torch.nn.functional as F


def _float(x, ndim):
    if not isinstance(x, torch.Tensor) or x.device.type != 'cpu' or x.dtype != torch.float32 or x.ndim != ndim or not x.numel() or not bool(torch.isfinite(x).all()):
        raise ValueError('finite nonempty CPU f32 tensor required')


def quantize_act(x):
    """Return padded s16 Q13 codes, s32 64-column sums and scalar f32 scale."""
    _float(x, 1)
    if x.numel() > 4096:
        raise ValueError('guest activation limit exceeded')
    peak = x.abs().max().clamp_min(1e-8)
    scale = peak / 8191.0
    inverse = 1.0 / scale
    q = torch.round(x * inverse).clamp(-8191,8191).to(torch.int16)
    pad = (-q.numel()) % 64
    q = F.pad(q,(0,pad))
    sums = q.to(torch.int32).reshape(-1,64).sum(-1,dtype=torch.int32)
    return q, sums, scale


def kv_quantize(x):
    """Head-by-dimension f32 -> signed int8 codes and per-head f32 scales."""
    _float(x, 2)
    peak = x.abs().amax(-1).clamp_min(1e-8)
    scale = peak / 127.0
    inverse = 1.0 / scale
    codes = torch.round(x * inverse[:,None]).clamp(-127,127).to(torch.int8)
    return codes,scale


def kv_store(k,v,ctx,pos,kc,ks,vc,vs):
    """Functional copy of the shared-C planar K / row-major V store."""
    _float(k,2); _float(v,2)
    if k.shape != v.shape or type(ctx) is not int or ctx <= 0 or ctx%8 or type(pos) is not int or not 0<=pos<ctx:
        raise ValueError('invalid KV geometry')
    h,d=k.shape
    expected=((h,ctx//8,d,8),(h,ctx),(h,ctx,d),(h,ctx))
    for value,shape,dtype in zip((kc,ks,vc,vs),expected,(torch.int8,torch.float32,torch.int8,torch.float32)):
        if not isinstance(value,torch.Tensor) or value.device.type!='cpu' or value.dtype!=dtype or tuple(value.shape)!=shape:
            raise ValueError('invalid KV bank')
    kq,k_scale=kv_quantize(k); vq,v_scale=kv_quantize(v)
    kc,ks,vc,vs=(x.clone() for x in (kc,ks,vc,vs))
    kc[:,pos//8,:,pos%8]=kq; ks[:,pos]=k_scale
    vc[:,pos,:]=vq; vs[:,pos]=v_scale
    return kc,ks,vc,vs


def gemv_q6(codes,scales,act,cols):
    """Unpacked INT4 weights, Q15 tiles and padded s16 act -> s32 Q6."""
    if not isinstance(codes,torch.Tensor) or codes.device.type!='cpu' or codes.ndim!=2 or codes.dtype not in (torch.int8,torch.int16,torch.int32,torch.int64):
        raise ValueError('invalid weights')
    rows,width=codes.shape
    if rows==0 or rows%8 or type(cols) is not int or cols!=width or cols<=0 or cols>4096 or cols%4:
        raise ValueError('unsupported matrix geometry')
    groups=(cols+63)//64
    if bool(((codes < -8)|(codes > 7)).any()): raise ValueError('invalid INT4 codes')
    if not isinstance(scales,torch.Tensor) or scales.device.type!='cpu' or scales.dtype not in (torch.int16,torch.int32,torch.int64) or tuple(scales.shape)!=(rows//8,groups) or bool(((scales<0)|(scales>32767)).any()):
        raise ValueError('invalid Q15 scales')
    if not isinstance(act,torch.Tensor) or act.device.type!='cpu' or act.dtype!=torch.int16 or tuple(act.shape)!=(groups*64,):
        raise ValueError('invalid activation codes')
    # The final partial tile's padding is not read by the shared C kernel.
    a=act.to(torch.int64); w=codes.to(torch.int64); total=torch.zeros(rows,dtype=torch.int64)
    for g in range(groups):
        start=g*64; end=min(start+64,cols)
        dot=(w[:,start:end]*a[start:end]).sum(-1,dtype=torch.int64)
        total+=torch.div(dot*scales[:,g].to(torch.int64).repeat_interleave(8),512,rounding_mode='floor')
    if bool(((total < -2147483648)|(total > 2147483647)).any()): raise OverflowError('Q6 accumulator overflow')
    return total.to(torch.int32)


def q6_epilogue(q,scale):
    if not isinstance(q,torch.Tensor) or q.device.type!='cpu' or q.dtype!=torch.int32 or q.ndim!=1 or not q.numel():
        raise ValueError('invalid Q6 vector')
    if not isinstance(scale,torch.Tensor) or scale.device.type!='cpu' or scale.dtype!=torch.float32 or scale.ndim!=0 or not torch.isfinite(scale) or not bool(scale>0):
        raise ValueError('invalid f32 scale')
    out=q.to(torch.float32)*(scale/64.0)
    if not bool(torch.isfinite(out).all()): raise OverflowError('nonfinite epilogue')
    return torch.where(out==0,torch.zeros_like(out),out)


def linear_ste(x,weight,codes,scales):
    """One-row exact shared-C forward, float dense identity-STE backward.

    `weight` is the float training parameter corresponding to the supplied
    tile codes/scales. The caller must regenerate those from the current weight.
    """
    _float(x,1); _float(weight,2)
    if tuple(weight.shape)!=tuple(codes.shape) or weight.shape[1]!=x.numel(): raise ValueError('weight geometry mismatch')
    q,_,scale=quantize_act(x.detach())
    exact=q6_epilogue(gemv_q6(codes,scales,q,x.numel()),scale)
    surrogate=F.linear(x,weight)
    return exact + (surrogate-surrogate.detach())


def kv_ste(x):
    """Single-token KV fake quantization; identity STE on dequantized values."""
    _float(x,2)
    q,scale=kv_quantize(x.detach())
    exact=q.to(torch.float32)*scale[:,None]
    return exact+(x-x.detach())


def encode_weight_q15(weight):
    """INT4 tile encoding from a float32 training matrix, in unpacked form.

    Uses the trainer's existing 8x64 max/7 code selection and Q15 scale
    rounding; clips scale to [1,32767] as trainer QAT does. An exporter may
    impose stricter scale range checks independently.
    """
    _float(weight,2)
    rows,cols=weight.shape
    if rows%8 or cols%4 or cols>4096: raise ValueError('unsupported weight geometry')
    groups=(cols+63)//64
    detached=weight.detach()
    padded=F.pad(detached,(0,groups*64-cols))
    tiles=padded.reshape(rows//8,8,groups,64).permute(0,2,1,3)
    source=(tiles.abs().amax((-1,-2),keepdim=True)/7.0).clamp_min(1e-8)
    codes=torch.round(tiles/source).clamp(-8,7).to(torch.int8)
    q15=torch.round(source.squeeze(-1).squeeze(-1)*32768).clamp(1,32767).to(torch.int32)
    return codes.permute(0,2,1,3).contiguous().reshape(rows,groups*64)[:,:cols],q15


def linear_ste_from_weight(x,weight):
    """Batchable CPU training adapter: Q13 -> INT4/Q15 Q6 -> f32 epilogue.

    This exactly matches those components on valid inputs, but not other
    decoder kernels. Forward batches integer dot products on the CPU.
    """
    if not isinstance(x,torch.Tensor) or x.device.type!='cpu' or x.dtype!=torch.float32 or x.ndim<1 or not x.numel() or not bool(torch.isfinite(x).all()):
        raise ValueError('finite nonempty CPU f32 tensor required')
    _float(weight,2)
    if x.shape[-1]!=weight.shape[1]: raise ValueError('weight geometry mismatch')
    codes,scales=encode_weight_q15(weight)
    flat=x.detach().reshape(-1,x.shape[-1])
    scale=flat.abs().amax(-1).clamp_min(1e-8)/8191.0
    act=torch.round(flat*(1.0/scale)[:,None]).clamp(-8191,8191).to(torch.int64)
    weights=codes.to(torch.int64)
    rows,cols=weight.shape
    total=torch.zeros((flat.shape[0],rows),dtype=torch.int64)
    # One independent floor per 64-column group, exactly as the C kernel.
    for g in range((cols+63)//64):
        start=g*64; end=min(start+64,cols)
        dot=act[:,start:end] @ weights[:,start:end].T
        factor=scales[:,g].to(torch.int64).repeat_interleave(8)
        total+=torch.div(dot*factor,512,rounding_mode='floor')
    if bool(((total < -2147483648)|(total > 2147483647)).any()):
        raise OverflowError('Q6 accumulator overflow')
    exact=total.to(torch.float32)*(scale[:,None]/64.0)
    if not bool(torch.isfinite(exact).all()): raise OverflowError('nonfinite epilogue')
    exact=torch.where(exact==0,torch.zeros_like(exact),exact)
    exact=exact.reshape(*x.shape[:-1],rows)
    surrogate=F.linear(x,weight)
    return exact+(surrogate-surrogate.detach())
