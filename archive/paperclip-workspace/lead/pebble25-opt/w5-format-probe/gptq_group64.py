# VENDORED COPY (tensor64-lead, 2026-11-24) of t64-pebble25-quality-20261121/gptq_group64.py
# source sha256 d55e30e39292a46e3c6f9f3a05fe58be434c7c2f2dc2075b2b87fe3c867ff576
# One change only: 5 bits is admitted (W5 group64 = 320 bits = 40 B/group).
# Nothing else in the packing/GPTQ code is modified; W4/W6/W8 must reproduce
# the published anchors exactly or this probe is invalid.
#!/usr/bin/env python3
"""Calibration-Hessian sequential error-feedback quantizer for Pebble25 group64.

The format is the same N64-relevant group64 signed W4/W6/W8 with one FP16
scale per row-group, so physical code/scales bytes are unchanged. An SPD
Hessian approximation and within-group reconstruction feedback choose codes.
No new trained parameters or per-layer FP32 compensators are stored.

This is a research CPU host surrogate, not a validated N64 decompressor.
"""
from __future__ import annotations
import math
import torch
import torch.nn.functional as F

GROUP=64
SCALE_FACTORS=(0.75,0.82,0.88,0.94,1.0,1.06,1.13,1.22,1.38)

def collect_activations(model,teacher_cases,matrix_names,max_samples_per_tensor=256):
    observations={}
    hooks=[]
    for name in matrix_names:
        if name=='wte.weight':continue
        module=model.get_submodule(name[:-7])
        def hook(module,args,key=name):
            x=args[0].detach().float().reshape(-1,args[0].shape[-1])
            observations.setdefault(key,[]).append(x.cpu().clone())
        hooks.append(module.register_forward_pre_hook(hook))
    def head_hook(module,args,output):
        y=output.detach().float().reshape(-1,output.shape[-1])
        observations.setdefault('wte.weight',[]).append(y.cpu().clone())
    hooks.append(model.lnf.register_forward_hook(head_hook))
    try:
        with torch.inference_mode():
            for case in teacher_cases:
                model(case['input_tokens'])
    finally:
        for h in hooks:h.remove()
    assert set(observations)==set(matrix_names),(set(observations)^set(matrix_names))
    samples={}
    for name,v in observations.items():
        x=torch.cat(v,dim=0)
        if x.shape[0]>max_samples_per_tensor:
            # Predeclared evenly spaced, deterministic sample extraction.
            ix=torch.linspace(0,x.shape[0]-1,max_samples_per_tensor).long()
            x=x.index_select(0,ix)
        samples[name]=x
    return samples

def quantize_gptq_group64(w,samples,bits,*,damp_pct=0.01,return_storage=False):
    if bits not in (4,5,6,8):raise ValueError(bits)
    if w.ndim!=2 or samples.ndim!=2 or samples.shape[1]!=w.shape[1]:
        raise ValueError('invalid shapes')
    nrow,K=w.shape
    ngroup=math.ceil(K/GROUP)
    pad=ngroup*GROUP-K
    w=F.pad(w.float(),(0,pad)) if pad else w.float()
    x=F.pad(samples.float(),(0,pad)) if pad else samples.float()
    result=torch.zeros_like(w)
    all_codes=torch.zeros_like(w,dtype=torch.int8)
    qmax=2**(bits-1)-1
    input_error_unquantized=0.
    input_error_quantized=0.
    quant_scales=[]
    with torch.inference_mode():
        for g in range(ngroup):
            left=g*GROUP;right=left+GROUP
            block=w[:,left:right].double()
            X=x[:,left:right].double()
            weight=block.abs().amax(-1)/qmax
            weight=torch.where(weight==0,torch.ones_like(weight),weight)
            # choose FP16 scale from a fixed predeclared factor grid, weighted
            # by observed activation magnitude (diagonal Hessian).
            hdiag=X.square().mean(0).clamp(min=1e-12)[None,:]
            best_loss=torch.full((nrow,),float('inf'),dtype=torch.float64)
            bestscale=weight
            for factor in SCALE_FACTORS:
                scale=(weight*factor).half().double().clamp(min=2**-24)
                Q=(block/scale[:,None]).round().clamp(-qmax,qmax)
                loss=((block-Q*scale[:,None]).square()*hdiag).sum(-1)
                mask=loss<best_loss
                best_loss=torch.where(mask,loss,best_loss)
                bestscale=torch.where(mask,scale,bestscale)
            # Hinv chol: matrix inverse is regularized and scale-invariant.
            H=X.T@X / max(1,X.shape[0])
            d=H.diag().mean().clamp(min=1e-12)
            H+=torch.eye(GROUP,dtype=torch.float64)*d*damp_pct
            try:
                U=torch.linalg.cholesky(torch.linalg.inv(H),upper=True)
            except RuntimeError:
                U=torch.linalg.cholesky(torch.linalg.inv(
                    H+torch.eye(GROUP,dtype=torch.float64)*(d*0.1+1e-8)),
                    upper=True)
            work=block.clone()
            quantized=torch.empty_like(block)
            codeblk=torch.empty_like(block,dtype=torch.int8)
            for j in range(GROUP):
                column=work[:,j]
                Q=(column/bestscale).round().clamp(-qmax,qmax)
                quantized[:,j]=Q*bestscale
                codeblk[:,j]=Q.to(torch.int8)
                delta=(column-quantized[:,j])/U[j,j]
                if j+1<GROUP:
                    work[:,j+1:]-=delta[:,None]*U[j,j+1:][None,:]
            if pad and g==ngroup-1:
                quantized[:,-pad:]=0
                codeblk[:,-pad:]=0
            result[:,left:right]=quantized.float()
            all_codes[:,left:right]=codeblk
            quant_scales.append(bestscale.half())
            # Actual activated pre/post single-group error diagnostic.
            baseline=(block @ X.T).float()
            current=(quantized @ X.T).float()
            input_error_unquantized+=float(baseline.square().mean())
            input_error_quantized+=float((baseline-current).square().mean())
    out=result[:,:K].contiguous()
    bytes_used=nrow*ngroup*(GROUP*bits//8+2)
    mse=float((w[:,:K]-out).square().mean())
    stats={
      'bits':bits,'rows':nrow,'K':K,'groups':ngroup,
      'payload_bytes':bytes_used,'total_packed_bytes':bytes_used,'fp16_scales':'one per row-group',
      'group64_codes_padded_tail':pad,'damping_pct':damp_pct,
      'weight_rms_error':float(torch.sqrt(torch.tensor(mse))),
      'group_sample_output_NMSE':input_error_quantized/max(input_error_unquantized,1e-12),
      'scale_sha256':__import__('hashlib').sha256(
           torch.stack(quant_scales,dim=1).numpy().astype('<f2').tobytes()).hexdigest(),
      'signed_codes_sha256':__import__('hashlib').sha256(
           all_codes.numpy().tobytes()).hexdigest(),
      'signed_code_min':int(all_codes.min()),'signed_code_max':int(all_codes.max()),
    }
    if not return_storage:
        return out,stats
    from wbit_packing import pack_signed_group64,unpack_signed_group64
    codes=all_codes.numpy().reshape(nrow,ngroup,GROUP)
    packed=pack_signed_group64(codes,bits)
    decoded=unpack_signed_group64(packed,nrow,ngroup,bits)
    assert (decoded==codes).all()
    scale_half=torch.stack(quant_scales,dim=1).numpy().astype('<f2')
    # Binary16 values x signed <=127 code products are exactly representable
    # in binary32, so reconstructed tensor must be bit-identical.
    decoded_f32=decoded.astype('f4')*scale_half.astype('f4')[:,:,None]
    decoded_f32=decoded_f32.reshape(nrow,ngroup*GROUP)[:,:K]
    if not __import__('numpy').array_equal(decoded_f32,out.numpy()):
        raise AssertionError('stored codes/scales fail exact FP32 decode witness')
    assert len(packed)+scale_half.nbytes==stats['payload_bytes']
    return out,stats,{'code_bytes':packed,'scale_bytes':scale_half.tobytes()}
