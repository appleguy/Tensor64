#!/usr/bin/env python3
"""Verify private later-attention captures, reconstructed arrays, and metrics."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
import later_reference as ref
HERE=Path(__file__).resolve().parent

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def main(out):
    out=Path(out);receipt=HERE/'later_attention_result.json'
    if (out/'result.json').read_bytes()!=receipt.read_bytes():raise ValueError('receipt mismatch')
    r=json.loads(receipt.read_text())
    for group in ('asset_hashes','source_hashes'):
        for path,digest in r[group].items():
            if sha(Path(path))!=digest:raise ValueError(group+' mismatch '+path)
    for group in ('capture_sha256','qat_sha256','reference_sha256'):
        for name,digest in r[group].items():
            if sha(out/name)!=digest:raise ValueError(group+' mismatch '+name)
    def read(name,dtype,n,h=0):
        v=np.fromfile(out/f'c.{name}.{h}',dtype)
        if v.size!=n:raise ValueError('shape '+name)
        return v
    q=read('q',np.float32,512).reshape(8,64)
    kc=np.stack([read('kc',np.int8,256*64,h).reshape(32,64,8)[0,:,:8].T for h in range(2)])
    vc=np.stack([read('vc',np.int8,512,h).reshape(8,64) for h in range(2)])
    ks=np.stack([read('ks',np.float32,8,h) for h in range(2)]);vs=np.stack([read('vs',np.float32,8,h) for h in range(2)])
    recon=ref.reconstruct(q,kc,ks,vc,vs)
    for name,v in recon.items():
        actual=(np.stack([read(name,v.dtype,8,h) for h in range(8)]) if name in ('kdots','scores','exps','prob','weighted','wcodes') else read(name,v.dtype,v.size).reshape(v.shape))
        if r['reference_exact_elements'][name]!=v.size or not np.array_equal(actual,v) or v.tobytes()!=(out/('reference.'+name)).read_bytes():raise ValueError('reconstruction '+name)
    def f(name,shape):
        x=np.fromfile(out/name,np.float32)
        if x.size!=np.prod(shape):raise ValueError('shape '+name)
        return x.reshape(shape)
    qatq=f('qat.q',(8,64));qatk=f('qat.k',(2,8,64));qatv=f('qat.v',(2,8,64));qato=f('qat.out',(8,64))
    ck=kc.astype(np.float32)*ks[:,:,None];cv=vc.astype(np.float32)*vs[:,:,None]
    pairs={'q_c_vs_qat':(q,qatq),'dequant_k_c_vs_qat':(ck,qatk),'dequant_v_c_vs_qat':(cv,qatv),
      'scores_c_vs_qat':(recon['scores'],f('reference.qat_scores',(8,8))),'prob_c_vs_qat':(recon['prob'],f('reference.qat_prob',(8,8))),
      'attention_c_vs_qat':(recon['a'],qato),'qat_manual_vs_actual_sdpa':(f('reference.qat_manual_out',(8,64)),qato),
      'scores_c_vs_float_same_dequantized_inputs':(recon['scores'],f('reference.c_float_scores',(8,8))),
      'prob_c_vs_float_same_dequantized_inputs':(recon['prob'],f('reference.c_float_prob',(8,8))),
      'attention_c_vs_float_same_dequantized_inputs':(recon['a'],f('reference.c_float_out',(8,64)))}
    def stats(x,y):
        d=np.abs(x.astype(np.float64)-y.astype(np.float64));ix=np.flatnonzero(d)
        return {'unequal':int(len(ix)),'first_unequal_flat':int(ix[0]) if len(ix) else None,'max_abs':float(d.max()),'mean_abs':float(d.mean())}
    if set(pairs)!=set(r['metrics']):raise ValueError('metrics set')
    for name,pair in pairs.items():
        if stats(*pair)!=r['metrics'][name]:raise ValueError('metric '+name)
    if (out/'host_trace.txt').read_text().splitlines()!=r['trace_anchor']:raise ValueError('trace')
    print('PASS: source/asset/capture pins, independent attention reconstruction, host anchors and metrics')
if __name__=='__main__':
    if len(sys.argv)!=2:raise SystemExit('usage: verify_later_attention.py PRIVATE_OUTPUT')
    main(sys.argv[1])
