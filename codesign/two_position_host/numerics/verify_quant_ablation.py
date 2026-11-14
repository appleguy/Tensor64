#!/usr/bin/env python3
"""Recompute and verify the quantization-factorial result and C captures."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1';os.environ['MKL_NUM_THREADS']='1'
import json,sys
from pathlib import Path
import numpy as np
import later_reference as lr
import quant_ablation_reference as ar
from quant_ablation import sha,stats
HERE=Path(__file__).resolve().parent

def verify(out,prior):
    out=Path(out);prior=Path(prior);receipt=HERE/'quant_ablation_result.json'
    if (out/'result.json').read_bytes()!=receipt.read_bytes():raise ValueError('receipt mismatch')
    r=json.loads(receipt.read_text())
    if sha(prior/'result.json')!=r['prior_receipt_sha256'] or (prior/'result.json').read_bytes()!=(HERE/'later_attention_result.json').read_bytes():raise ValueError('prior receipt')
    for name,digest in r['input_sha256'].items():
        if sha(prior/name)!=digest:raise ValueError('input '+name)
    for name,digest in r['artifacts_sha256'].items():
        if sha(out/name)!=digest:raise ValueError('artifact '+name)
    for path,digest in r['source_sha256'].items():
        if sha(Path(path))!=digest:raise ValueError('source '+path)
    def read(path,dtype,shape):
        x=np.fromfile(path,dtype)
        if x.size!=np.prod(shape):raise ValueError('shape '+str(path))
        return x.reshape(shape)
    q=read(prior/'qat.q',np.float32,(8,64));k=read(prior/'qat.k',np.float32,(2,8,64));v=read(prior/'qat.v',np.float32,(2,8,64));qat=read(prior/'qat.out',np.float32,(8,64))
    a=ar.factorial(q,k,v);c=lr.reconstruct(q,a['kcodes'],a['kscale'],a['vcodes'],a['vscale'])
    if not np.array_equal(a['qcodes'],c['qcodes']) or not np.array_equal(a['qscale'],c['qscale']):raise ValueError('query quantizer')
    checks={'kc':a['kcodes'],'ks':a['kscale'],'vc':a['vcodes'],'vs':a['vscale'],**{n:c[n] for n in ('qcodes','qscale','kdots','wcodes','wscale','vdots','a')}}
    if set(checks)!=set(r['component_exact_elements']):raise ValueError('component set')
    for name,x in checks.items():
        if r['component_exact_elements'][name]!=x.size or (out/('c.'+name)).read_bytes()!=x.tobytes() or (out/('reference.'+name)).read_bytes()!=x.tobytes():raise ValueError('C/reference '+name)
    for group in ('variants','effects','probs'):
        for mask,x in a[group].items():
            if (out/f'{group}.{mask}').read_bytes()!=x.tobytes():raise ValueError('factorial '+group+str(mask))
    names=['none','q','k','qk','v','qv','kv','qkv'];zero=np.zeros((8,64))
    for mask in range(8):
        if r['variants_vs_none'][names[mask]]!=stats(a['variants'][mask],a['variants'][0]):raise ValueError('variant '+str(mask))
    for mask in range(1,8):
        if r['factorial_effects'][names[mask]]!=stats(a['effects'][mask],zero):raise ValueError('effect '+str(mask))
    for name,x,y in [('actual_c_vs_full_quantized_float64',checks['a'],a['variants'][7]),('actual_c_vs_float64_unquantized',checks['a'],a['variants'][0]),('qat_sdpa_vs_float64_unquantized',qat,a['variants'][0])]:
        if r[name]!=stats(x,y):raise ValueError('metric '+name)
    print('PASS: pins, same-input C quantizers and integer path, all factorial arrays, interactions and metrics')
if __name__=='__main__':
    if len(sys.argv)!=3:raise SystemExit('usage: verify_quant_ablation.py PRIVATE_OUTPUT PRIVATE_PRIOR')
    verify(*sys.argv[1:])
