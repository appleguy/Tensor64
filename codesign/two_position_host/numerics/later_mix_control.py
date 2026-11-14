#!/usr/bin/env python3
"""Swap captured probabilities and values in float64 as an attribution control."""
import hashlib,json,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run(out):
    out=Path(out);r=json.loads((out/'result.json').read_text())
    if (out/'result.json').read_bytes()!=(HERE/'later_attention_result.json').read_bytes():raise ValueError('receipt mismatch')
    for group in ('capture_sha256','qat_sha256','reference_sha256'):
        for name,digest in r[group].items():
            if sha(out/name)!=digest:raise ValueError('input hash '+name)
    def read(name,dtype,shape):
        x=np.fromfile(out/name,dtype)
        if x.size!=np.prod(shape):raise ValueError('shape')
        return x.reshape(shape)
    cp=read('reference.prob',np.float32,(8,8)).astype(np.float64)
    qp=read('reference.qat_prob',np.float32,(8,8)).astype(np.float64)
    vc=np.stack([read('c.vc.'+str(h),np.int8,(8,64)) for h in range(2)])
    vs=np.stack([read('c.vs.'+str(h),np.float32,(8,)) for h in range(2)])
    cv=(vc.astype(np.float32)*vs[:,:,None]).astype(np.float64)
    qv=read('qat.v',np.float32,(2,8,64)).astype(np.float64)
    def accum(p,v):return np.einsum('ht,htd->hd',p,np.repeat(v,4,axis=0))
    cc=accum(cp,cv);qc=accum(qp,cv);cq=accum(cp,qv);qq=accum(qp,qv)
    def stats(x,y):
        d=np.abs(x-y);return {'max_abs':float(d.max()),'mean_abs':float(d.mean())}
    metrics={'change_prob_keep_c_values':stats(cc,qc),'change_values_keep_c_prob':stats(cc,cq),
             'both_changed_c_to_qat':stats(cc,qq),'change_prob_keep_qat_values':stats(cq,qq),'change_values_keep_qat_prob':stats(qc,qq)}
    result={'schema':'b-wza2-later-attention-mix-v1','input_receipt_sha256':sha(out/'result.json'),'source_sha256':sha(Path(__file__)),'metrics':metrics,
            'limitations':'float64 counterfactual; C probabilities captured; QAT probabilities recomputed manually; captured QAT and C values are not matched; maxima are not additive'}
    (out/'mix_result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(metrics,indent=2))
if __name__=='__main__':
    if len(sys.argv)!=2:raise SystemExit('usage: later_mix_control.py PRIVATE_OUTPUT')
    run(sys.argv[1])
