#!/usr/bin/env python3
"""Independent packing check: quantize checkpoint head_a/head_b per 8x64 tile (absmax/7, q15 scale) and compare to z3_head.bin."""
import sys, numpy as np, torch, oracle as o
P='/Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom/'
ck=torch.load(P+'final-e1.pt',map_location='cpu',weights_only=False,mmap=True); sd=ck.get('model',ck.get('model_state_dict',ck))
blob=open(P+'exp-e1/z3_head.bin','rb').read()
for name,(rows,cols),(c0,c1,s0,s1) in [('head_a',(128,512),(0,32768,32768,33024)),('head_b',(16384,128),(33024,33024+1048576,33024+1048576,len(blob)))]:
    w=sd[name].float().numpy().astype(np.float64)
    if w.shape==(cols,rows): w=w.T   # checkpoint stores [in,out]
    assert w.shape==(rows,cols),w.shape
    ew,es=o.decode_tiles(blob[c0:c1],blob[s0:s1],rows,cols)
    t=w.reshape(rows//8,8,cols//64,64); amax=np.abs(t).max(axis=(1,3))
    out={}
    for den in (7.0,8.0):
        sc=np.clip(np.rint(amax/den*32768),0,32767)                 # q15 scale = dequant step
        step=(sc/32768.0)[:,None,:,None]; step=np.where(step==0,1,step)
        code=np.clip(np.rint(t/step),-8,7).reshape(rows,cols).astype(np.int16)
        ut=t.astype(np.float32); ua=np.abs(ut).max(axis=(1,3)); ustep=np.where(ua==0,1,ua/np.float32(den))[:,None,:,None].astype(np.float32)
        code2=np.clip(np.rint(ut/ustep),-8,7).reshape(rows,cols).astype(np.int16)
        out[den]=dict(scale=float((sc.astype(np.int64)==es).mean()),code_q15step=float((code==ew).mean()),code_fp32_unrounded_step=float((code2==ew).mean()))
    print(name,'tile-scale/code match fraction by absmax divisor:',out)
